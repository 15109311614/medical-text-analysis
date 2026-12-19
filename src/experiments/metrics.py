"""Evaluation metrics for medical entity extraction.

Computes per-entity-type Precision, Recall, and F1, plus macro/micro averages.
Also includes error classification for detailed extraction comparison.
"""

from typing import Dict, List, Tuple

from src.extraction.entities import MedicalEntities
from src.utils.logger import setup_logger

logger = setup_logger("experiments.metrics")


def _normalize_strings(items: List[str]) -> List[str]:
    """Normalize strings for comparison: lowercase, strip, deduplicate."""
    seen = set()
    result = []
    for item in items:
        norm = item.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            result.append(item.strip())
    return result


def _match_string_lists(predicted: List[str], ground_truth: List[str]) -> Tuple[int, int, int]:
    """Compute TP, FP, FN for string list comparison with fuzzy matching."""
    pred_norm = _normalize_strings(predicted)
    gt_norm = _normalize_strings(ground_truth)

    pred_set = set(pred_norm)
    gt_set = set(gt_norm)

    tp = 0
    matched_gt = set()
    matched_pred = set()

    for p in pred_set:
        p_key = p.lower().replace(" ", "")
        for g in gt_set:
            if g in matched_gt:
                continue
            g_key = g.lower().replace(" ", "")
            # Exact match
            if p_key == g_key:
                tp += 1
                matched_gt.add(g)
                matched_pred.add(p)
                break
            # Substring match
            if p_key in g_key or g_key in p_key:
                tp += 1
                matched_gt.add(g)
                matched_pred.add(p)
                break

    fn = len(gt_set) - len(matched_gt)
    fp = len(pred_set) - len(matched_pred)

    return tp, fp, fn


def _match_indicator_lists(predicted: List, ground_truth: List) -> Tuple[int, int, int]:
    """Compare test indicator lists."""
    pred_names = [ti.name if hasattr(ti, 'name') else str(ti) for ti in predicted]
    gt_names = [ti.name if hasattr(ti, 'name') else str(ti) for ti in ground_truth]
    return _match_string_lists(pred_names, gt_names)


def _match_medication_lists(predicted: List, ground_truth: List) -> Tuple[int, int, int]:
    """Compare medication lists."""
    pred_names = [m.name if hasattr(m, 'name') else str(m) for m in predicted]
    gt_names = [m.name if hasattr(m, 'name') else str(m) for m in ground_truth]
    return _match_string_lists(pred_names, gt_names)


def compute_entity_f1(
    predicted: MedicalEntities,
    ground_truth: MedicalEntities,
) -> Dict[str, Dict[str, float]]:
    """Compute per-entity-type Precision, Recall, F1."""
    results = {}

    matchers = {
        "disease_names": (predicted.disease_names, ground_truth.disease_names, _match_string_lists),
        "symptoms": (predicted.symptoms, ground_truth.symptoms, _match_string_lists),
        "test_indicators": (predicted.test_indicators, ground_truth.test_indicators, _match_indicator_lists),
        "treatment_plans": (predicted.treatment_plans, ground_truth.treatment_plans, _match_string_lists),
        "medication_info": (predicted.medication_info, ground_truth.medication_info, _match_medication_lists),
    }

    for entity_type, (pred, gt, matcher) in matchers.items():
        tp, fp, fn = matcher(pred, gt)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        results[entity_type] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_count": len(pred),
            "gt_count": len(gt),
        }

    return results


def compute_macro_f1(all_predictions: List[MedicalEntities],
                     all_ground_truths: List[MedicalEntities]) -> Dict[str, float]:
    """Compute macro-averaged F1 across all samples."""
    entity_types = [
        "disease_names", "symptoms", "test_indicators",
        "treatment_plans", "medication_info",
    ]
    type_f1_sums = {t: 0.0 for t in entity_types}
    valid_counts = {t: 0 for t in entity_types}

    for pred, gt in zip(all_predictions, all_ground_truths):
        f1_scores = compute_entity_f1(pred, gt)
        for entity_type in entity_types:
            f1_scores[entity_type]["f1"]
            type_f1_sums[entity_type] += f1_scores[entity_type]["f1"]
            valid_counts[entity_type] += 1

    macro_f1 = {}
    for entity_type in entity_types:
        count = max(valid_counts[entity_type], 1)
        macro_f1[entity_type] = round(type_f1_sums[entity_type] / count, 4)

    macro_f1["overall"] = round(
        sum(macro_f1.values()) / len(entity_types), 4
    )
    return macro_f1


def compute_aggregate_metrics(
    all_predictions: List[MedicalEntities],
    all_ground_truths: List[MedicalEntities],
) -> Dict[str, Dict[str, float]]:
    """Compute aggregate (micro) metrics across all samples."""
    entity_types = [
        "disease_names", "symptoms", "test_indicators",
        "treatment_plans", "medication_info",
    ]

    total_tp = {t: 0 for t in entity_types}
    total_fp = {t: 0 for t in entity_types}
    total_fn = {t: 0 for t in entity_types}

    for pred, gt in zip(all_predictions, all_ground_truths):
        scores = compute_entity_f1(pred, gt)
        for entity_type in entity_types:
            total_tp[entity_type] += scores[entity_type]["tp"]
            total_fp[entity_type] += scores[entity_type]["fp"]
            total_fn[entity_type] += scores[entity_type]["fn"]

    aggregate = {}
    for entity_type in entity_types:
        tp, fp, fn = total_tp[entity_type], total_fp[entity_type], total_fn[entity_type]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        aggregate[entity_type] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return aggregate


# ============================================================
# Error Classification for Extraction Comparison
# ============================================================

def _classify_string_errors(pred_list, gt_list):
    """Classify each predicted string as correct, missed, or hallucinated."""
    pred_set = set(p.strip().lower() for p in pred_list if p.strip())
    gt_set = set(g.strip().lower() for g in gt_list if g.strip())

    correct = []
    missed = []
    hallucinated = []

    for g in gt_list:
        g_norm = g.strip().lower()
        if g_norm in pred_set:
            correct.append(g)
        else:
            # Check fuzzy matches
            matched = False
            for p in pred_list:
                p_norm = p.strip().lower()
                if p_norm in g_norm or g_norm in p_norm:
                    correct.append(f"{g} ≈ {p}")
                    matched = True
                    break
            if not matched:
                missed.append(g)

    for p in pred_list:
        p_norm = p.strip().lower()
        if p_norm not in gt_set:
            # Check if it was partial-matched above
            already_matched = any(p.strip() in c.split(" ≈ ") for c in correct if " ≈ " in c)
            if not already_matched:
                matched = False
                for g in gt_list:
                    g_norm = g.strip().lower()
                    if p_norm in g_norm or g_norm in p_norm:
                        matched = True
                        break
                if not matched:
                    hallucinated.append(p)

    return correct, missed, hallucinated


def _classify_indicator_errors(pred_list, gt_list):
    """Classify test indicator errors with field-level comparison."""
    pred_by_name = {}
    for ti in pred_list:
        name = ti.name.strip() if hasattr(ti, 'name') else str(ti)
        pred_by_name[name.lower()] = ti

    gt_by_name = {}
    for ti in gt_list:
        name = ti.name.strip() if hasattr(ti, 'name') else str(ti)
        gt_by_name[name.lower()] = ti

    correct = []
    partial = []
    missed = []
    hallucinated = []

    for g_name, gt in gt_by_name.items():
        if g_name in pred_by_name:
            pred = pred_by_name[g_name]
            # Compare fields
            p_val = (getattr(pred, 'value', '') or '').strip()
            g_val = (getattr(gt, 'value', '') or '').strip()
            if p_val == g_val:
                correct.append(gt.name.strip())
            else:
                partial.append({
                    "name": gt.name.strip(),
                    "expected_value": g_val,
                    "got_value": p_val,
                })
        else:
            # Fuzzy name match
            found = False
            for p_name, pred in pred_by_name.items():
                if p_name in g_name or g_name in p_name:
                    partial.append({
                        "name": gt.name.strip(),
                        "matched_as": pred.name.strip(),
                    })
                    found = True
                    break
            if not found:
                missed.append(gt.name.strip())

    for p_name, pred in pred_by_name.items():
        if p_name not in gt_by_name:
            found = any(p_name in g or g in p_name for g in gt_by_name)
            if not found:
                hallucinated.append(pred.name.strip())

    return correct, partial, missed, hallucinated


def _classify_medication_errors(pred_list, gt_list):
    """Classify medication errors with field-level comparison."""
    pred_by_name = {}
    for m in pred_list:
        name = m.name.strip() if hasattr(m, 'name') else str(m)
        pred_by_name[name.lower()] = m

    gt_by_name = {}
    for m in gt_list:
        name = m.name.strip() if hasattr(m, 'name') else str(m)
        gt_by_name[name.lower()] = m

    correct = []
    partial = []
    missed = []
    hallucinated = []

    for g_name, gt in gt_by_name.items():
        if g_name in pred_by_name:
            pred = pred_by_name[g_name]
            p_dosage = (getattr(pred, 'dosage', '') or '').strip()
            g_dosage = (getattr(gt, 'dosage', '') or '').strip()
            p_freq = (getattr(pred, 'frequency', '') or '').strip()
            g_freq = (getattr(gt, 'frequency', '') or '').strip()
            if p_dosage == g_dosage and p_freq == g_freq:
                correct.append(gt.name.strip())
            else:
                partial.append({
                    "name": gt.name.strip(),
                    "expected": f"{g_dosage} {g_freq}".strip(),
                    "got": f"{p_dosage} {p_freq}".strip(),
                })
        else:
            found = False
            for p_name, pred in pred_by_name.items():
                if p_name in g_name or g_name in p_name:
                    partial.append({
                        "name": gt.name.strip(),
                        "matched_as": pred.name.strip(),
                    })
                    found = True
                    break
            if not found:
                missed.append(gt.name.strip())

    for p_name, pred in pred_by_name.items():
        if p_name not in gt_by_name:
            found = any(p_name in g or g in p_name for g in gt_by_name)
            if not found:
                hallucinated.append(pred.name.strip())

    return correct, partial, missed, hallucinated


def classify_extraction_errors(predicted: MedicalEntities,
                                ground_truth: MedicalEntities) -> dict:
    """Classify extraction errors per entity type.

    Returns:
        dict with keys "disease_names", "symptoms", "test_indicators",
        "treatment_plans", "medication_info", each containing:
        {"correct": [...], "partial": [...], "missed": [...], "hallucinated": [...]}
    """
    simple_types = ["disease_names", "symptoms", "treatment_plans"]
    result = {}

    for entity_type, pred, gt in [
        ("disease_names", predicted.disease_names, ground_truth.disease_names),
        ("symptoms", predicted.symptoms, ground_truth.symptoms),
        ("treatment_plans", predicted.treatment_plans, ground_truth.treatment_plans),
    ]:
        correct, missed, hallucinated = _classify_string_errors(pred, gt)
        result[entity_type] = {
            "correct": correct,
            "partial": [],
            "missed": missed,
            "hallucinated": hallucinated,
        }

    correct_ti, partial_ti, missed_ti, hallucinated_ti = _classify_indicator_errors(
        predicted.test_indicators, ground_truth.test_indicators
    )
    result["test_indicators"] = {
        "correct": correct_ti,
        "partial": partial_ti,
        "missed": missed_ti,
        "hallucinated": hallucinated_ti,
    }

    correct_med, partial_med, missed_med, hallucinated_med = _classify_medication_errors(
        predicted.medication_info, ground_truth.medication_info
    )
    result["medication_info"] = {
        "correct": correct_med,
        "partial": partial_med,
        "missed": missed_med,
        "hallucinated": hallucinated_med,
    }

    return result


def error_summary_table(error_classification: dict) -> list:
    """Convert error classification to a flat list of error summary rows."""
    rows = []
    for entity_type, errors in error_classification.items():
        correct = len(errors.get("correct", []))
        partial = len(errors.get("partial", []))
        missed = len(errors.get("missed", []))
        hallucinated = len(errors.get("hallucinated", []))
        total = correct + partial + missed + hallucinated
        rows.append({
            "实体类型": entity_type,
            "正确": correct,
            "部分正确": partial,
            "遗漏": missed,
            "幻觉": hallucinated,
            "准确率": round(correct / total, 3) if total > 0 else 0,
        })
    return rows
