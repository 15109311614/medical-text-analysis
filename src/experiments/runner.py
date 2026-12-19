"""Experiment orchestrator: runs all experiments and generates summary report."""

import json
import os
from datetime import datetime

import config
from src.utils.logger import setup_logger

logger = setup_logger("experiments.runner")


def run_all_experiments(
    num_prompt_samples: int = 30,
    num_quantization_samples: int = 20,
    num_batch_samples: int = 32,
) -> dict:
    """Run all experiments and return summary."""
    summary = {
        "timestamp": datetime.now().isoformat(),
        "experiments": {},
    }

    # Check prerequisites
    annotations_path = os.path.join(config.SYNTHETIC_DIR, "annotations.json")
    texts_dir = os.path.join(config.SYNTHETIC_DIR, "texts")

    if not os.path.exists(annotations_path) or not os.path.exists(texts_dir):
        print("=" * 60)
        print("Dataset not found. Generating synthetic dataset first...")
        print("=" * 60)
        from src.data.synthetic_generator import SyntheticMedicalDataGenerator
        gen = SyntheticMedicalDataGenerator(seed=42)
        gen.generate_dataset(320)
        gen.save_dataset()
        print("Dataset generated.\n")

    print("=" * 60)
    print("MEDICAL NLP EXPERIMENTS — COMPARATIVE ANALYSIS")
    print("=" * 60)

    # ---- Experiment 1: Prompt Template Comparison ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Prompt Template Comparison")
    print("=" * 60)
    try:
        from src.experiments.prompt_comparison import run_prompt_comparison
        prompt_results = run_prompt_comparison(num_samples=num_prompt_samples)
        summary["experiments"]["prompt_comparison"] = {
            "status": "completed",
            "num_samples": num_prompt_samples,
            "results": prompt_results,
        }
    except Exception as e:
        logger.error(f"Experiment 1 failed: {e}")
        summary["experiments"]["prompt_comparison"] = {"status": "failed", "error": str(e)}

    # ---- Experiment 2: Quantization Comparison ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Quantization Comparison (FP16 vs INT8)")
    print("=" * 60)
    try:
        from src.experiments.quantization_comparison import run_quantization_comparison
        quant_results = run_quantization_comparison(num_samples=num_quantization_samples)
        summary["experiments"]["quantization_comparison"] = {
            "status": "completed",
            "num_samples": num_quantization_samples,
            "results": quant_results,
        }
    except Exception as e:
        logger.error(f"Experiment 2 failed: {e}")
        summary["experiments"]["quantization_comparison"] = {"status": "failed", "error": str(e)}

    # ---- Experiment 3: Batch Size Comparison ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Batch Size Comparison")
    print("=" * 60)
    try:
        from src.experiments.batch_comparison import run_batch_comparison
        batch_results = run_batch_comparison(num_samples=num_batch_samples)
        summary["experiments"]["batch_comparison"] = {
            "status": "completed",
            "num_samples": num_batch_samples,
            "results": batch_results,
        }
    except Exception as e:
        logger.error(f"Experiment 3 failed: {e}")
        summary["experiments"]["batch_comparison"] = {"status": "failed", "error": str(e)}

    # ---- Experiment 4: Per-Entity Type Evaluation ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Per-Entity Type Evaluation")
    print("=" * 60)
    print("(Results included in Experiment 1's per-entity metrics)")

    # ---- Summary Report ----
    print("\n" + "=" * 60)
    print("EXPERIMENTS COMPLETE — SUMMARY")
    print("=" * 60)
    for exp_name, exp_data in summary["experiments"].items():
        status = exp_data.get("status", "unknown")
        print(f"  {exp_name}: {status}")

    # Save final summary
    summary_path = os.path.join(config.EXPERIMENT_DIR, "experiment_summary.json")
    os.makedirs(config.EXPERIMENT_DIR, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    run_all_experiments()
