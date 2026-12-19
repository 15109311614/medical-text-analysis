"""Long document segmentation and chunked entity extraction.

Processes medical documents exceeding the model's context window by splitting
into overlapping chunks, extracting from each chunk, and merging results.
"""

import re
from typing import List, Tuple

from src.data.preprocessor import chunk_text
from src.extraction.entities import MedicalEntities, TestIndicator, Medication
from src.utils.logger import setup_logger

logger = setup_logger("processing.long_doc")


class LongDocProcessor:
    """Chunk long documents, extract entities per chunk, merge results."""

    def __init__(self, max_chars_per_chunk: int = 3000, overlap: int = 200):
        self.max_chars = max_chars_per_chunk
        self.overlap = overlap

    def segment(self, text: str) -> List[str]:
        """Segment a long document into overlapping chunks at sentence boundaries."""
        if len(text) <= self.max_chars:
            return [text]
        chunks = chunk_text(text, max_chars=self.max_chars, overlap=self.overlap)
        logger.info(f"Document segmented into {len(chunks)} chunks "
                     f"(original length: {len(text)} chars)")
        return chunks

    def merge_entities(self, entities_list: List[MedicalEntities]) -> MedicalEntities:
        """Merge extracted entities from multiple chunks, deduplicating intelligently."""
        merged = MedicalEntities()

        seen_diseases = set()
        seen_symptoms = set()
        seen_treatments = set()
        seen_indicators = {}
        seen_medications = {}

        for entities in entities_list:
            for d in entities.disease_names:
                d_clean = d.strip()
                if d_clean and d_clean not in seen_diseases:
                    seen_diseases.add(d_clean)
                    merged.disease_names.append(d_clean)

            for s in entities.symptoms:
                s_clean = s.strip()
                if s_clean and s_clean not in seen_symptoms:
                    seen_symptoms.add(s_clean)
                    merged.symptoms.append(s_clean)

            for ti in entities.test_indicators:
                name = ti.name.strip()
                if name and name not in seen_indicators:
                    seen_indicators[name] = ti
                    merged.test_indicators.append(ti)

            for t in entities.treatment_plans:
                t_clean = t.strip()
                if t_clean and t_clean not in seen_treatments:
                    seen_treatments.add(t_clean)
                    merged.treatment_plans.append(t_clean)

            for m in entities.medication_info:
                key = (m.name.strip(), m.dosage.strip())
                if m.name.strip() and key not in seen_medications:
                    seen_medications[key] = m
                    merged.medication_info.append(m)

        merged.source_text = entities_list[0].source_text if entities_list else ""
        merged.extraction_time = entities_list[-1].extraction_time if entities_list else ""
        merged.confidence = (
            sum(e.confidence for e in entities_list) / len(entities_list)
            if entities_list else 0.0
        )

        logger.info(
            f"Merged {len(entities_list)} chunks: "
            f"{len(merged.disease_names)} diseases, "
            f"{len(merged.symptoms)} symptoms, "
            f"{len(merged.test_indicators)} indicators, "
            f"{len(merged.treatment_plans)} treatments, "
            f"{len(merged.medication_info)} medications"
        )
        return merged

    def process(self, text: str, extract_fn) -> Tuple[MedicalEntities, dict]:
        """Process a long document: segment, extract per chunk, merge.

        Args:
            text: The full document text.
            extract_fn: A callable that takes text and returns MedicalEntities.

        Returns:
            (merged_entities, stats_dict)
        """
        chunks = self.segment(text)
        stats = {
            "total_chars": len(text),
            "num_chunks": len(chunks),
            "chunk_sizes": [len(c) for c in chunks],
            "is_long_document": len(chunks) > 1,
        }

        entities_list = []
        for i, chunk in enumerate(chunks):
            try:
                entities = extract_fn(chunk)
                entities_list.append(entities)
            except Exception as e:
                logger.error(f"Chunk {i + 1}/{len(chunks)} extraction failed: {e}")
                entities_list.append(MedicalEntities())

        merged = self.merge_entities(entities_list)
        return merged, stats
