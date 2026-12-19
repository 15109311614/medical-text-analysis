"""Experiment 3: Batch size comparison.

Tests different batch sizes (1, 4, 8, 16) for throughput and latency.
"""

import json
import os
import time
from typing import List

import torch

import config
from src.model.loader import ModelManager
from src.prompts.templates import get_template
from src.utils.gpu_monitor import get_gpu_info
from src.utils.logger import setup_logger

logger = setup_logger("experiments.batch")


def run_batch_comparison(
    num_samples: int = 32,
    output_dir: str = None,
) -> List[dict]:
    """Run batch size comparison experiment."""
    output_dir = output_dir or os.path.join(config.EXPERIMENT_DIR, "batch_comparison")
    os.makedirs(output_dir, exist_ok=True)

    # Load samples
    texts_dir = os.path.join(config.SYNTHETIC_DIR, "texts")
    text_files = sorted([
        os.path.join(texts_dir, f)
        for f in os.listdir(texts_dir)
        if f.endswith(".txt")
    ])[:num_samples]

    texts = []
    for f in text_files:
        with open(f, "r", encoding="utf-8") as fp:
            texts.append(fp.read())

    template = get_template("few-shot")

    # Ensure model is loaded
    mgr = ModelManager.get_instance(quantization=config.QUANTIZATION)
    logger.info(f"Model loaded with {config.QUANTIZATION}")

    results = []

    for batch_size in config.BATCH_SIZES:
        logger.info(f"Testing batch_size={batch_size}")

        batch_texts = texts[:batch_size]
        messages_batch = [template.build_messages(t) for t in batch_texts]

        # Warmup
        _ = mgr.generate_batch(messages_batch[:1], max_tokens=32)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # Measure
        latencies = []
        for _ in range(3):  # 3 runs for stability
            start = time.time()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            responses = mgr.generate_batch(messages_batch, max_tokens=256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.time() - start
            latencies.append(elapsed)

        avg_latency = sum(latencies) / len(latencies)
        total_tokens = sum(
            len(mgr.tokenizer.encode(r)) for r in responses
        )
        throughput = total_tokens / avg_latency if avg_latency > 0 else 0
        per_sample_latency = avg_latency / batch_size if batch_size > 0 else avg_latency

        gpu = get_gpu_info()

        result = {
            "batch_size": batch_size,
            "avg_total_latency_s": round(avg_latency, 4),
            "per_sample_latency_s": round(per_sample_latency, 4),
            "total_tokens_generated": total_tokens,
            "throughput_tokens_per_s": round(throughput, 1),
            "gpu_memory_used_gb": gpu.get("gpu_memory_used_gb"),
            "num_runs": 3,
        }
        results.append(result)

        print(f"Batch size {batch_size}: throughput={throughput:.1f} tok/s, "
              f"latency={per_sample_latency:.4f}s/sample, "
              f"VRAM={gpu.get('gpu_memory_used_gb')}GB")

    # Save results
    result_path = os.path.join(output_dir, "batch_comparison_results.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


if __name__ == "__main__":
    run_batch_comparison(num_samples=32)
