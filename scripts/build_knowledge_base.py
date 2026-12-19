"""Build a local medical knowledge base from text documents.

Supports custom directories of .txt / .md files. Uses TF-IDF for offline
embedding — no internet or model downloads required.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.qa.rag_engine import RAGMedicalQA
from src.utils.logger import setup_logger

logger = setup_logger("build_kb")


def build_from_directory(
    source_dir: str = None,
    kb_dir: str = None,
    rebuild: bool = False,
) -> bool:
    """Build knowledge base from any directory of text files.

    Supports .txt and .md files. Each file becomes a knowledge base document
    identified by its filename (without extension).

    Args:
        source_dir: Directory containing .txt / .md files.
        kb_dir: Output directory for the knowledge base index.
        rebuild: Force rebuild even if index exists.

    Returns:
        True if successful, False otherwise.
    """
    kb_dir = kb_dir or os.path.join(config.BASE_DIR, "data", "knowledge_base")
    source_dir = source_dir or os.path.join(config.SYNTHETIC_DIR, "texts")

    if not os.path.isdir(source_dir):
        logger.error(f"Source directory not found: {source_dir}")
        return False

    documents = []
    supported_exts = {".txt", ".md", ".markdown"}

    for filename in sorted(os.listdir(source_dir)):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in supported_exts:
            continue

        filepath = os.path.join(source_dir, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            try:
                with open(filepath, "r", encoding="gbk") as f:
                    content = f.read()
            except Exception as e:
                logger.warning(f"Failed to read {filename}: {e}")
                continue
        except Exception as e:
            logger.warning(f"Failed to read {filename}: {e}")
            continue

        if not content or not content.strip():
            continue

        doc_id = os.path.splitext(filename)[0]
        documents.append({
            "id": doc_id,
            "title": filename,
            "content": content,
            "doc_type": "通用",
        })

    if not documents:
        logger.error(f"No .txt / .md files found in: {source_dir}")
        return False

    logger.info(f"Building knowledge base from {len(documents)} files in {source_dir}...")

    rag = RAGMedicalQA(knowledge_base_dir=kb_dir)
    count = rag.build_knowledge_base(documents, rebuild=rebuild)

    logger.info(f"Knowledge base built: {count} documents → {kb_dir}")
    return True


def build_from_synthetic_dataset(kb_dir=None, rebuild=False):
    """Convenience: build from the synthetic dataset directory."""
    source = os.path.join(config.SYNTHETIC_DIR, "texts")
    return build_from_directory(source_dir=source, kb_dir=kb_dir, rebuild=rebuild)


if __name__ == "__main__":
    rebuild = "--rebuild" in sys.argv
    # Support: python build_knowledge_base.py [source_dir]
    source = sys.argv[1] if len(sys.argv) > 1 else None
    if source:
        build_from_directory(source_dir=source, rebuild=rebuild)
    else:
        build_from_synthetic_dataset(rebuild=rebuild)
