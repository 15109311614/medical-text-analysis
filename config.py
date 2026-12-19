"""Global configuration for the Medical Text Analysis System."""

import os

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.environ.get("MEDICAL_MODEL_NAME", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
MODEL_PATH = os.environ.get("MEDICAL_MODEL_PATH", "").strip()
MODEL_CACHE_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "data")
SYNTHETIC_DIR = os.path.join(DATASET_DIR, "synthetic")
EXPERIMENT_DIR = os.path.join(BASE_DIR, "experiments")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# ---- Model Settings ----
MAX_NEW_TOKENS = 1536
TEMPERATURE = 0.3
TOP_P = 0.9
REPETITION_PENALTY = 1.1
CONTEXT_LENGTH = 4096

# Quantization: "fp16", "int8", "int4", or "none"
QUANTIZATION = os.environ.get("MEDICAL_QUANTIZATION", "int4")

# ---- API Settings ----
API_HOST = "127.0.0.1"
API_PORT = int(os.environ.get("MEDICAL_API_PORT", "8000"))

# ---- Experiment Settings ----
BATCH_SIZES = [1, 4, 8, 16]
TEST_SPLIT_RATIO = 0.3

# ---- Dataset Settings ----
SYNTHETIC_SAMPLES = 320
DOC_TYPES = ["门诊病历摘要", "出院小结", "检验报告描述"]
DOC_TYPE_DISTRIBUTION = {"门诊病历摘要": 130, "出院小结": 110, "检验报告描述": 80}

# ---- Entity Types ----
ENTITY_TYPES = [
    "disease_names",
    "symptoms",
    "test_indicators",
    "treatment_plans",
    "medication_info",
]

# ---- Long Document Processing ----
CHUNK_MAX_CHARS = 3000
CHUNK_OVERLAP = 200
LONG_DOC_THRESHOLD = 3000  # Auto-enable chunking when text exceeds this

# ---- Batch Processing ----
BATCH_MAX_WORKERS = 2  # Concurrent API calls (keep low for single GPU)

# ---- RAG Knowledge Base ----
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")
RAG_TOP_K = 5
# Embedding: TF-IDF char_wb 2-4 gram (offline, no model download required)
TFIDF_MAX_FEATURES = 2048

# ---- Trend Analysis ----
TREND_TOP_N = 10  # Default number of top items in trend charts
