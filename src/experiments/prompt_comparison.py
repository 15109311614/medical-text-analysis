"""Experiment 1: Prompt template comparison.

Compares 3+ prompt design strategies on the synthetic test set.
Measures per-entity F1, overall macro F1, and JSON validity rate.
"""

import json
import os
import time
from typing import Dict, List

from openai import OpenAI

import config
from src.experiments.metrics import compute_aggregate_metrics, compute_entity_f1
from src.extraction.entities import MedicalEntities, Medication, TestIndicator
from src.extraction.parser import parse_entities
from src.prompts.templates import TEMPLATES, get_template
from src.utils.logger import setup_logger

logger = setup_logger("experiments.prompt_comparison")


def _build_gt_entities(annotations: dict) -> MedicalEntities:
    """Build MedicalEntities from ground truth annotations."""
    gt = MedicalEntities()
    gt.disease_names = annotations.get("disease_names", [])
    gt.symptoms = annotations.get("symptoms", [])
    gt.treatment_plans = annotations.get("treatment_plans", [])
    for ti in annotations.get("test_indicators", []):
        gt.test_indicators.append(TestIndicator(**ti) if isinstance(ti, dict) else TestIndicator(name=str(ti)))
    for m in annotations.get("medication_info", []):
        gt.medication_info.append(Medication(**m) if isinstance(m, dict) else Medication(name=str(m)))
    return gt


def run_prompt_comparison(
    api_base_url: str = None,
    num_samples: int = 30,
    output_dir: str = None,
) -> List[dict]:
    """Run the prompt template comparison experiment."""
    api_base_url = api_base_url or f"http://{config.API_HOST}:{config.API_PORT}/v1"
    client = OpenAI(base_url=api_base_url, api_key="local")
    output_dir = output_dir or os.path.join(config.EXPERIMENT_DIR, "prompt_comparison")
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    annotations_path = os.path.join(config.SYNTHETIC_DIR, "annotations.json")
    texts_dir = os.path.join(config.SYNTHETIC_DIR, "texts")

    with open(annotations_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # Build sample list
    samples = []
    for ann in annotations[:num_samples]:
        text_path = os.path.join(texts_dir, f"{ann['id']}.txt")
        if os.path.exists(text_path):
            with open(text_path, "r", encoding="utf-8") as f:
                text = f.read()
            samples.append({
                "id": ann["id"],
                "text": text,
                "annotations": ann["annotations"],
            })

    logger.info(f"Running prompt comparison on {len(samples)} samples")

    all_results = []

    for template_name, template in TEMPLATES.items():
        logger.info(f"Testing template: {template_name}")
        predictions = []
        ground_truths = []
        valid_count = 0
        total_time = 0.0
        per_sample_results = []

        for sample in samples:
            messages = template.build_messages(sample["text"])

            try:
                start = time.time()
                response = client.chat.completions.create(
                    model="deepseek-r1-distill-qwen-1.5b",
                    messages=[{"role": m["role"], "content": m["content"]} for m in messages],
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_NEW_TOKENS,
                )
                elapsed = time.time() - start
                total_time += elapsed

                raw = response.choices[0].message.content
                pred_entities = parse_entities(raw)
                gt_entities = _build_gt_entities(sample["annotations"])

                f1_scores = compute_entity_f1(pred_entities, gt_entities)
                valid_count += 1

                predictions.append(pred_entities)
                ground_truths.append(gt_entities)
                per_sample_results.append({
                    "sample_id": sample["id"],
                    "f1_scores": f1_scores,
                    "elapsed": elapsed,
                })
            except Exception as e:
                logger.error(f"Error processing {sample['id']} with {template_name}: {e}")

        # Aggregate metrics
        if predictions:
            aggregate = compute_aggregate_metrics(predictions, ground_truths)
        else:
            aggregate = {}

        n = max(valid_count, 1)
        result = {
            "template_name": template_name,
            "description": template.description,
            "num_samples": len(samples),
            "valid_responses": valid_count,
            "validity_rate": round(valid_count / len(samples), 4) if samples else 0,
            "avg_time_per_sample": round(total_time / n, 3),
            "aggregate_metrics": aggregate,
            "per_sample": per_sample_results,
        }
        all_results.append(result)

        # Compute per-entity F1 summary
        print(f"\n{'='*60}")
        print(f"Template: {template_name} ({template.description})")
        print(f"Validity rate: {result['validity_rate']:.2%}")
        print(f"Avg time: {result['avg_time_per_sample']:.2f}s")
        print(f"{'Entity Type':<20} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print("-" * 56)
        for entity_type in config.ENTITY_TYPES:
            m = aggregate.get(entity_type, {})
            print(f"{entity_type:<20} {m.get('precision', 0):<12.4f} {m.get('recall', 0):<12.4f} {m.get('f1', 0):<12.4f}")

        # Compute macro F1
        macro_f1s = [aggregate.get(t, {}).get('f1', 0) for t in config.ENTITY_TYPES]
        macro_f1 = sum(macro_f1s) / len(macro_f1s) if macro_f1s else 0
        print(f"{'MACRO AVG':<20} {'':12} {'':12} {macro_f1:<12.4f}")

    # Save results
    result_path = os.path.join(output_dir, "prompt_comparison_results.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logger.info(f"Results saved to {result_path}")

    return all_results


if __name__ == "__main__":
    run_prompt_comparison(num_samples=30)
