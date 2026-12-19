"""Data importer: read TXT, Markdown, CSV files with encoding detection."""

import csv
import os
from typing import Dict, List, Optional

from src.utils.logger import setup_logger

logger = setup_logger("data.importer")

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".csv"}


def detect_encoding(file_path: str) -> str:
    """Detect file encoding. Uses chardet if available, falls back to UTF-8."""
    try:
        import chardet
        with open(file_path, "rb") as f:
            raw = f.read(10000)
        result = chardet.detect(raw)
        return result.get("encoding", "utf-8") or "utf-8"
    except ImportError:
        return "utf-8"


def read_single_file(file_path: str) -> Dict[str, str]:
    """Read a single text file and return its content with metadata."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported format: {ext}. Supported: {SUPPORTED_EXTENSIONS}")

    encoding = detect_encoding(file_path)

    with open(file_path, "r", encoding=encoding, errors="replace") as f:
        content = f.read()

    return {
        "filename": os.path.basename(file_path),
        "filepath": file_path,
        "format": ext.lstrip("."),
        "encoding": encoding,
        "content": content.strip(),
        "size_bytes": os.path.getsize(file_path),
    }


def read_csv_file(file_path: str) -> List[dict]:
    """Read a CSV file and return rows as dicts."""
    encoding = detect_encoding(file_path)
    rows = []
    with open(file_path, "r", encoding=encoding, errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def read_directory(dir_path: str, recursive: bool = False) -> List[dict]:
    """Read all supported files in a directory."""
    results = []
    for root, dirs, files in os.walk(dir_path):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                file_path = os.path.join(root, filename)
                try:
                    result = read_single_file(file_path)
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to read {file_path}: {e}")
        if not recursive:
            break
    return results


def import_data(source: str) -> List[dict]:
    """Import data from a file or directory. Smart detection of source type."""
    if os.path.isfile(source):
        try:
            return [read_single_file(source)]
        except Exception:
            pass
        try:
            rows = read_csv_file(source)
            return [{"filename": os.path.basename(source), "rows": rows}]
        except Exception:
            raise ValueError(f"Cannot parse file: {source}")
    elif os.path.isdir(source):
        return read_directory(source)
    else:
        raise FileNotFoundError(f"Source not found: {source}")
