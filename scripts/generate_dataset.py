"""Generate synthetic medical text dataset."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.synthetic_generator import SyntheticMedicalDataGenerator


def main():
    print("Generating synthetic medical text dataset...")
    gen = SyntheticMedicalDataGenerator(seed=42)
    gen.generate_dataset(320)
    gen.save_dataset()
    print(f"\nDone! Generated {len(gen.samples)} samples.")

    # Show a preview
    print("\n--- Preview of first sample ---")
    if gen.samples:
        s = gen.samples[0]
        print(f"ID: {s['id']}")
        print(f"Type: {s['doc_type']}")
        print(f"Text (first 300 chars): {s['text'][:300]}...")
        print(f"Diseases: {s['annotations']['disease_names']}")
        print(f"Symptoms: {s['annotations']['symptoms'][:5]}")


if __name__ == "__main__":
    main()
