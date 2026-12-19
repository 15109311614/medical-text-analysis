"""Text preprocessing: cleaning, chunking, and normalization for medical texts."""

import re
from typing import List


def clean_text(text: str) -> str:
    """Clean and normalize medical text."""
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)
    # Normalize full-width characters
    text = text.replace("　", " ")
    # Strip
    text = text.strip()
    return text


def chunk_text(text: str, max_chars: int = 3000, overlap: int = 200) -> List[str]:
    """Split long text into overlapping chunks for processing."""
    text = clean_text(text)
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end >= len(text):
            chunks.append(text[start:])
            break
        # Try to split at sentence boundary
        boundary = text.rfind("。", start, end)
        if boundary == -1 or boundary < start + max_chars // 2:
            boundary = text.rfind("；", start, end)
        if boundary == -1 or boundary < start + max_chars // 2:
            boundary = text.rfind("\n", start, end)
        if boundary == -1 or boundary < start + max_chars // 2:
            boundary = end

        chunks.append(text[start:boundary + 1])
        start = boundary + 1 - overlap

    return chunks


def detect_document_type(text: str) -> str:
    """Attempt to detect the type of medical document."""
    text_100 = text[:200]

    discharge_keywords = ["出院小结", "出院诊断", "入院日期", "出院日期", "住院号", "住院经过"]
    outpatient_keywords = ["主诉", "现病史", "体格检查", "门诊", "就诊时间", "初步诊断"]
    lab_keywords = ["检验报告", "报告号", "送检科室", "检验项目", "标本类型", "参考范围"]

    discharge_score = sum(1 for kw in discharge_keywords if kw in text_100)
    outpatient_score = sum(1 for kw in outpatient_keywords if kw in text_100)
    lab_score = sum(1 for kw in lab_keywords if kw in text_100)

    scores = {
        "出院小结": discharge_score,
        "门诊病历摘要": outpatient_score,
        "检验报告描述": lab_score,
    }

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "未知类型"
    return best


def extract_sections(text: str) -> dict:
    """Extract common medical document sections."""
    sections = {}
    patterns = {
        "主诉": r"主诉[：:]\s*(.+?)(?=[。；\n]|既往|现病|查体|体格|辅助|诊断|治疗|$)",
        "现病史": r"现病史[：:]\s*(.+?)(?=既往|查体|体格|辅助|诊断|治疗|$)",
        "既往史": r"既往史[：:]\s*(.+?)(?=查体|体格|辅助|诊断|治疗|$)",
        "诊断": r"诊断[：:]\s*(.+?)(?=治疗|处理|$)",
        "治疗": r"(?:治疗|处理意见|治疗方案)[：:]\s*(.+?)(?=$)",
    }

    for section, pattern in patterns.items():
        match = re.search(pattern, text, re.DOTALL)
        if match:
            sections[section] = match.group(1).strip()

    return sections
