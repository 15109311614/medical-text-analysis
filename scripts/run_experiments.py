"""Run all comparative experiments."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiments.runner import run_all_experiments


def main():
    print("Starting comparative experiments...")
    print("Make sure the API server is running on http://127.0.0.1:8000")
    print()
    run_all_experiments(
        num_prompt_samples=30,
        num_quantization_samples=20,
        num_batch_samples=32,
    )


if __name__ == "__main__":
    main()
