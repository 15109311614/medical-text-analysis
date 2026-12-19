"""Data exporter: save extraction results as JSON and CSV."""

import csv
import json
import os
from datetime import datetime
from typing import List, Optional

from src.utils.logger import setup_logger

logger = setup_logger("data.exporter")


def flatten_entities(entities: dict) -> dict:
    """Flatten nested entities for CSV export."""
    flat = {}
    flat["disease_names"] = "；".join(entities.get("disease_names", []))
    flat["symptoms"] = "；".join(entities.get("symptoms", []))
    flat["treatment_plans"] = "；".join(entities.get("treatment_plans", []))

    meds = entities.get("medication_info", [])
    med_strs = []
    for m in meds:
        parts = [m.get("name", "")]
        if m.get("dosage"):
            parts.append(m["dosage"])
        if m.get("frequency"):
            parts.append(m["frequency"])
        if m.get("route"):
            parts.append(m["route"])
        med_strs.append(" ".join(parts))
    flat["medication_info"] = "；".join(med_strs)

    indicators = entities.get("test_indicators", [])
    ind_strs = []
    for ind in indicators:
        parts = [ind.get("name", "")]
        if ind.get("value"):
            parts.append(ind["value"])
        if ind.get("unit"):
            parts.append(ind["unit"])
        ind_strs.append(" ".join(parts))
    flat["test_indicators"] = "；".join(ind_strs)

    return flat


def export_json(
    results: List[dict],
    output_path: Optional[str] = None,
) -> str:
    """Export extraction results to JSON format."""
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join("outputs", "json", f"extraction_{timestamp}.json")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    export_data = {
        "export_time": datetime.now().isoformat(),
        "total_records": len(results),
        "results": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    logger.info(f"Exported {len(results)} records to JSON: {output_path}")
    return output_path


def export_csv(
    results: List[dict],
    output_path: Optional[str] = None,
) -> str:
    """Export extraction results to CSV format."""
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join("outputs", "csv", f"extraction_{timestamp}.csv")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    csv_rows = []
    for result in results:
        row = {
            "id": result.get("id", ""),
            "source": result.get("source", ""),
            "doc_type": result.get("doc_type", ""),
        }
        entities = result.get("entities", {})
        row.update(flatten_entities(entities))
        csv_rows.append(row)

    if not csv_rows:
        logger.warning("No data to export")
        return ""

    fieldnames = [
        "id", "source", "doc_type",
        "disease_names", "symptoms", "test_indicators",
        "treatment_plans", "medication_info",
    ]

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    logger.info(f"Exported {len(csv_rows)} records to CSV: {output_path}")
    return output_path
