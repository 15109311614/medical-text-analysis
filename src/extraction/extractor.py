"""Medical entity extraction pipeline."""

import time
from datetime import datetime
from typing import Generator, List

from openai import OpenAI

import config
from src.extraction.entities import MedicalEntities
from src.extraction.parser import parse_entities, validate_entities
from src.prompts.templates import PromptTemplate, get_template
from src.utils.logger import setup_logger

logger = setup_logger("extraction.extractor")

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "disease_names": {
            "type": "array", "items": {"type": "string"},
            "description": "疾病诊断名称列表，没有时为空数组"
        },
        "symptoms": {
            "type": "array", "items": {"type": "string"},
            "description": "临床症状列表，没有时为空数组"
        },
        "test_indicators": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "string"},
                    "unit": {"type": "string"},
                    "normal_range": {"type": "string"}
                },
                "required": ["name", "value", "unit", "normal_range"]
            },
            "description": "检查指标列表，没有时为空数组"
        },
        "treatment_plans": {
            "type": "array", "items": {"type": "string"},
            "description": "治疗方案列表，没有时为空数组"
        },
        "medication_info": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "dosage": {"type": "string"},
                    "frequency": {"type": "string"},
                    "duration": {"type": "string"},
                    "route": {"type": "string"}
                },
                "required": ["name", "dosage", "frequency", "duration", "route"]
            },
            "description": "用药信息列表，没有时为空数组"
        }
    },
    "required": ["disease_names", "symptoms", "test_indicators",
                 "treatment_plans", "medication_info"]
}


class MedicalEntityExtractor:
    """Main extraction pipeline using OpenAI-compatible API."""

    def __init__(
        self,
        api_base_url: str = None,
        template_name: str = "few-shot",
    ):
        api_base_url = api_base_url or f"http://{config.API_HOST}:{config.API_PORT}/v1"
        self.client = OpenAI(base_url=api_base_url, api_key="local")
        self.template = get_template(template_name)

    def set_template(self, template_name: str):
        """Switch to a different prompt template."""
        self.template = get_template(template_name)
        logger.info(f"Switched to template: {template_name}")

    def extract(self, text: str) -> MedicalEntities:
        """Extract medical entities from a single text."""
        messages = self.template.build_messages(text)

        start_time = time.time()
        response = self.client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in messages
            ],
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_NEW_TOKENS,
            extra_body={"guided_json": EXTRACTION_SCHEMA},
        )
        elapsed = time.time() - start_time

        raw_text = response.choices[0].message.content

        entities = parse_entities(raw_text)
        entities.source_text = text[:200]
        entities.extraction_time = datetime.now().isoformat()
        entities.confidence = validate_entities(entities).get("completeness", 0.0)

        logger.info(f"Extraction completed in {elapsed:.2f}s, confidence={entities.confidence:.2f}")
        return entities

    def extract_batch(
        self, texts: List[str], batch_size: int = 4
    ) -> List[MedicalEntities]:
        """Extract entities from a batch of texts."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for text in batch:
                try:
                    entities = self.extract(text)
                    results.append(entities)
                except Exception as e:
                    logger.error(f"Extraction failed for text [{i}:{i+len(batch)}]: {e}")
                    results.append(MedicalEntities())
        return results

    def extract_with_stream(
        self, text: str
    ) -> Generator[str, None, MedicalEntities]:
        """Extract entities with streaming response."""
        messages = self.template.build_messages(text)

        stream = self.client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in messages
            ],
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_NEW_TOKENS,
            extra_body={"guided_json": EXTRACTION_SCHEMA},
            stream=True,
        )

        full_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response += token
                yield token

        entities = parse_entities(full_response)
        return entities
