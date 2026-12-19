"""Experiment 2: Quantization deployment comparison (FP16 vs INT8).

Compares memory usage, inference latency, and output quality across quantization modes.
"""

import json
import os
import time
from typing import Dict, List

import torch

import config
from src.experiments.metrics import compute_entity_f1
from src.extraction.entities import MedicalEntities, Medication, TestIndicator
from src.extraction.parser import parse_entities
from src.model.loader import ModelManager
from src.prompts.templates import get_template
from src.utils.gpu_monitor import get_gpu_info
from src.utils.logger import setup_logger

logger = setup_logger("experiments.quantization")


def run_quantization_comparison(
    num_samples: int = 20,
    output_dir: str = None,
) -> List[dict]:
    """Run FP16 vs INT8 comparison."""
    output_dir = output_dir or os.path.join(config.EXPERIMENT_DIR, "quantization_comparison")
    os.makedirs(output_dir, exist_ok=True)

    # Load samples
    annotations_path = os.path.join(config.SYNTHETIC_DIR, "annotations.json")
    texts_dir = os.path.join(config.SYNTHETIC_DIR, "texts")

    with open(annotations_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    samples = []
    for ann in annotations[:num_samples]:
        text_path = os.path.join(texts_dir, f"{ann['id']}.txt")
        if os.path.exists(text_path):
            with open(text_path, "r", encoding="utf-8") as f:
                text = f.read()
            samples.append({"id": ann["id"], "text": text, "annotations": ann["annotations"]})

    template = get_template("few-shot")

    results = []

    for quant_mode in ["fp16", "int8"]:
        logger.info(f"Testing quantization: {quant_mode}")

        # Unload existing model
        if ModelManager._instance:
            ModelManager._instance.unload()

        # Measure memory before loading
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem_before = get_gpu_info().get("gpu_memory_used_gb", 0) or 0

        try:
            mgr = ModelManager.get_instance(quantization=quant_mode)
        except Exception as e:
            logger.error(f"Failed to load model with {quant_mode}: {e}")
            results.append({
                "quantization": quant_mode,
                "status": "failed",
                "error": str(e),
            })
            continue

        mem_after = mgr.get_model_info().get("vram_allocated_gb", 0)
        model_mem = mem_after - mem_before

        predictions = []
        ground_truths = []
        latencies = []

        # Warmup
        msgs = template.build_messages(samples[0]["text"])
        _ = mgr.generate(msgs, max_tokens=64)

        for sample in samples:
            msgs = template.build_messages(sample["text"])

            start = time.time()
            torch.cuda.synchronize()
            response = mgr.generate(msgs, max_tokens=1024)
            torch.cuda.synchronize()
            elapsed = time.time() - start
            latencies.append(elapsed)

            pred = parse_entities(response)
            gt = MedicalEntities()
            gt.disease_names = sample["annotations"].get("disease_names", [])
            gt.symptoms = sample["annotations"].get("symptoms", [])
            gt.treatment_plans = sample["annotations"].get("treatment_plans", [])
            for ti in sample["annotations"].get("test_indicators", []):
                gt.test_indicators.append(TestIndicator(**ti) if isinstance(ti, dict) else TestIndicator(name=str(ti)))
            for m in sample["annotations"].get("medication_info", []):
                gt.medication_info.append(Medication(**m) if isinstance(m, dict) else Medication(name=str(m)))

            predictions.append(pred)
            ground_truths.append(gt)

        # Compute quality metrics
        f1_scores = []
        for pred, gt in zip(predictions, ground_truths):
            scores = compute_entity_f1(pred, gt)
            macro = sum(s["f1"] for s in scores.values()) / max(len(scores), 1)
            f1_scores.append(macro)

        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0

        result = {
            "quantization": quant_mode,
            "model_memory_gb": round(model_mem, 2),
            "num_samples": len(samples),
            "avg_latency_seconds": round(avg_latency, 3),
            "avg_macro_f1": round(avg_f1, 4),
            "latencies": [round(l, 3) for l in latencies],
            "f1_scores": [round(f, 4) for f in f1_scores],
        }
        results.append(result)

        print(f"\nQuantization: {quant_mode}")
        print(f"  Model VRAM: {result['model_memory_gb']} GB")
        print(f"  Avg latency: {result['avg_latency_seconds']:.3f}s")
        print(f"  Avg Macro F1: {result['avg_macro_f1']:.4f}")

    # Save results
    result_path = os.path.join(output_dir, "quantization_comparison_results.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


if __name__ == "__main__":
    run_quantization_comparison(num_samples=20)
