"""Model manager: loading, inference, and streaming for DeepSeek-R1-Distill-Qwen-1.5B."""

import gc
import threading
from typing import Generator, List, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

import config
from src.utils.logger import setup_logger

logger = setup_logger("model.loader")


class ModelManager:
    """Singleton manager for model loading and inference."""

    _instance: Optional["ModelManager"] = None
    _model = None
    _tokenizer = None

    def __new__(cls, quantization: str = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    @classmethod
    def get_instance(cls, quantization: str = None) -> "ModelManager":
        if cls._instance is None or not cls._instance._initialized:
            cls._instance = cls.__new__(cls)
            cls._instance._initialized = False
        if not cls._instance._initialized:
            cls._instance._initialize(quantization or config.QUANTIZATION)
        return cls._instance

    def _initialize(self, quantization: str):
        logger.info(f"Loading model {config.MODEL_NAME} (quantization={quantization})...")
        self.quantization = quantization
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        load_kwargs = {"trust_remote_code": True}

        if quantization == "int8" and self.device == "cuda":
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"
        elif quantization == "int4" and self.device == "cuda":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = "auto"
        elif quantization == "fp16" and self.device == "cuda":
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["device_map"] = "auto"

        try:
            model_path = self._find_model_path()
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True,
                cache_dir=config.MODEL_CACHE_DIR,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path, **load_kwargs,
                cache_dir=config.MODEL_CACHE_DIR,
            )
            self._model.eval()

            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            logger.info(
                f"Model loaded. VRAM used: {torch.cuda.memory_allocated() / 1024**3:.1f} GB"
                if self.device == "cuda" else "Model loaded on CPU"
            )
            self._initialized = True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _find_model_path(self) -> str:
        """Find the model in local cache or use HF name (auto-download)."""
        import os
        if config.MODEL_PATH:
            if not os.path.isfile(os.path.join(config.MODEL_PATH, "config.json")):
                raise FileNotFoundError(f"Configured model folder has no config.json: {config.MODEL_PATH}")
            return config.MODEL_PATH
        if os.path.isdir(config.MODEL_NAME):
            return config.MODEL_NAME
        # Use only a cache directory matching the configured model name.
        local_name = config.MODEL_NAME.rsplit("/", 1)[-1]
        local_dir = os.path.join(config.MODEL_CACHE_DIR, local_name)
        if os.path.isfile(os.path.join(local_dir, "config.json")):
            return local_dir
        # Transformers resolves its own local Hub cache and downloads if needed.
        logger.info(f"Resolving model from Hugging Face: {config.MODEL_NAME}")
        return config.MODEL_NAME

    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    def get_model_info(self) -> dict:
        info = {
            "model_name": config.MODEL_NAME,
            "quantization": self.quantization,
            "device": self.device,
        }
        if self.device == "cuda":
            info["vram_allocated_gb"] = round(
                torch.cuda.memory_allocated() / 1024**3, 2
            )
            info["vram_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            )
        return info

    def generate(
        self,
        messages: List[dict],
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
    ) -> str:
        """Synchronous generation: chat messages -> complete response."""
        max_tokens = max_tokens or config.MAX_NEW_TOKENS
        temperature = temperature or config.TEMPERATURE
        top_p = top_p or config.TOP_P

        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self._tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if temperature > 0 else None,
                do_sample=temperature > 0,
                repetition_penalty=config.REPETITION_PENALTY,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        input_len = inputs.input_ids.shape[1]
        generated = outputs[0][input_len:]
        response = self._tokenizer.decode(generated, skip_special_tokens=True)
        # DeepSeek-R1 outputs thinking in <think>...</think>, extract final answer
        response = self._strip_thinking(response)
        return response

    def generate_stream(
        self,
        messages: List[dict],
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
    ) -> Generator[str, None, None]:
        """Streaming generation: yields tokens one by one."""
        max_tokens = max_tokens or config.MAX_NEW_TOKENS
        temperature = temperature or config.TEMPERATURE
        top_p = top_p or config.TOP_P

        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self._tokenizer(text, return_tensors="pt").to(self.device)

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs = {
            **inputs,
            "max_new_tokens": max_tokens,
            "temperature": temperature if temperature > 0 else None,
            "top_p": top_p if temperature > 0 else None,
            "do_sample": temperature > 0,
            "repetition_penalty": config.REPETITION_PENALTY,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "streamer": streamer,
        }

        thread = threading.Thread(target=self._model.generate, kwargs=gen_kwargs)
        thread.start()

        for token_text in streamer:
            yield token_text

        thread.join()

    def generate_batch(
        self,
        messages_batch: List[List[dict]],
        max_tokens: int = None,
        temperature: float = None,
    ) -> List[str]:
        """Batch generation for multiple message sets."""
        max_tokens = max_tokens or config.MAX_NEW_TOKENS
        temperature = temperature or config.TEMPERATURE

        texts = [
            self._tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            for msgs in messages_batch
        ]

        inputs = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.CONTEXT_LENGTH,
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                repetition_penalty=config.REPETITION_PENALTY,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        responses = []
        for i, output in enumerate(outputs):
            input_len = (inputs.attention_mask[i] == 1).sum().item()
            generated = output[input_len:]
            response = self._tokenizer.decode(generated, skip_special_tokens=True)
            responses.append(response)

        return responses

    @staticmethod
    def _strip_thinking(response: str) -> str:
        """Extract final answer from DeepSeek-R1's thinking format."""
        # Remove content between <think> and </think> if present
        import re
        # If response has a thinking block, extract content after it
        if '</think>' in response or '<｜end▁of▁thinking｜>' in response:
            # Try to get content after </think>
            parts = re.split(r'</think>', response, maxsplit=1)
            if len(parts) > 1:
                response = parts[1].strip()
            # Also remove <answer> tags if present
            response = re.sub(r'</?answer>', '', response)
        return response.strip()

    def unload(self):
        """Free GPU memory by unloading the model."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._initialized = False
        logger.info("Model unloaded from memory")
