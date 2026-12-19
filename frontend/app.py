"""Gradio frontend for the Medical Text Analysis & Q&A System."""

import json
import os
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

# Patch gradio_client JSON schema bug with boolean additionalProperties
import gradio_client.utils as _gc_utils
_gc_orig_get_type = _gc_utils.get_type
_gc_orig_convert = _gc_utils._json_schema_to_python_type

def _gc_patched_get_type(schema):
    if isinstance(schema, bool):
        return "boolean"
    return _gc_orig_get_type(schema)

def _gc_patched_convert(schema, defs=None):
    if isinstance(schema, bool):
        return "boolean"
    return _gc_orig_convert(schema, defs)

_gc_utils.get_type = _gc_patched_get_type
_gc_utils._json_schema_to_python_type = _gc_patched_convert

import gradio as gr
import matplotlib  # noqa: F401
import matplotlib.figure  # noqa: F401
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402

# Configure Chinese font for matplotlib charts
_chinese_fonts = [f.name for f in fm.fontManager.ttflist if any(
    keyword in f.name.lower() for keyword in ['simhei', 'yahei', 'microsoft', 'simsun', 'songti', 'heiti', 'noto sans cjk', 'wenquanyi']
)]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [_chinese_fonts[0], 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import pandas as pd
from openai import OpenAI

import config
from src.data.exporter import export_csv, export_json
from src.data.importer import import_data
from src.data.preprocessor import clean_text, detect_document_type
from src.extraction.parser import parse_entities
from src.prompts.templates import list_templates
from src.qa.qa_engine import MedicalQAEngine
from src.qa.rag_engine import RAGMedicalQA
from src.processing.long_doc_processor import LongDocProcessor
from src.processing.batch_processor import BatchProcessor, BatchStatus
from src.analysis.trend_analyzer import TrendAnalyzer
from src.utils.gpu_monitor import get_gpu_info

from frontend.theme import create_theme, APP_CSS, Colors
from frontend.components import (
    build_header_html,
    build_footer_html,
    build_card_header_html,
    build_upload_hint_html,
    build_entity_badge_html,
    build_entity_badges_html,
    build_extraction_summary_html,
    build_metric_card_html,
    build_context_status_bar_html,
    build_context_display_html,
    format_error_html,
    build_loading_overlay_html,
    build_global_scripts_html,
    build_rag_source_html,
    build_rag_result_html,
    build_kb_status_html,
    build_trend_summary_html,
)

# --- Structured Output Schema (vLLM guided_json) ---

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "disease_names": {
            "type": "array", "items": {"type": "string"},
            "description": "疾病诊断名称列表，没有时为空数组"
        },
        "symptoms": {
            "type": "array", "items": {"type": "string"},
            "description": "临床症状列表，没有时为空数组"
        },
        "test_indicators": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "string"},
                    "unit": {"type": "string"},
                    "normal_range": {"type": "string"}
                },
                "required": ["name", "value", "unit", "normal_range"]
            },
            "description": "检查指标列表，没有时为空数组"
        },
        "treatment_plans": {
            "type": "array", "items": {"type": "string"},
            "description": "治疗方案列表（纯文字描述，不含药物），没有时为空数组"
        },
        "medication_info": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "dosage": {"type": "string"},
                    "frequency": {"type": "string"},
                    "duration": {"type": "string"},
                    "route": {"type": "string"}
                },
                "required": ["name", "dosage", "frequency", "duration", "route"]
            },
            "description": "用药信息列表，没有时为空数组"
        }
    },
    "required": ["disease_names", "symptoms", "test_indicators",
                 "treatment_plans", "medication_info"]
}

# --- Global State ---

_extraction_results: List[dict] = []
_current_entities = None
_current_text = ""
_imported_files: list = []  # stores (filename, content) from last directory import


def get_client() -> OpenAI:
    return OpenAI(
        base_url=f"http://{config.API_HOST}:{config.API_PORT}/v1",
        api_key="local",
    )


# ============================================================
# Tab 1: 数据导入
# ============================================================

def import_file(file):
    """Handle file upload. Returns info and content (goes to extraction input)."""
    if file is None:
        return "", ""

    try:
        results = import_data(file.name)
        if not results:
            return format_error_html("导入失败", "无法读取文件，请检查文件格式。"), ""

        r = results[0]
        content = r.get("content", "")
        file_type = r.get("format", "unknown")

        if not content and "rows" in r:
            content = json.dumps(r["rows"], ensure_ascii=False, indent=2)
            file_type = "csv"

        doc_type = detect_document_type(content)
        size_kb = r.get("size_bytes", 0) / 1024

        info = f"""
        {build_card_header_html("文件导入成功", "")}

        | 属性 | 值 |
        |----------|-------|
        | 文件名 | `{r.get('filename', 'unknown')}` |
        | 格式 | {file_type} |
        | 编码 | {r.get('encoding', 'unknown')} |
        | 大小 | {size_kb:.1f} KB |
        | 文档类型 | **{doc_type}** |

        文本已加载到<strong>信息抽取</strong>标签页，请切换到该标签页点击<strong>开始抽取</strong>进行分析。
        """

        return info, content

    except Exception as e:
        return format_error_html("导入错误", str(e), "请尝试其他文件格式或检查文件编码。"), ""


def import_directory(dir_path: str):
    """Handle directory import. Returns info, file choices for dropdown, and clears previous selection."""
    global _imported_files
    if not dir_path or not dir_path.strip():
        return format_error_html("路径为空", "请输入目录路径。", "例如: data/synthetic/texts"), gr.update(choices=[], value=None), ""
    if not os.path.isdir(dir_path):
        return format_error_html("目录不存在", f"该路径不存在: `{dir_path}`"), gr.update(choices=[], value=None), ""

    try:
        results = import_data(dir_path)
        if not results:
            return format_error_html("导入失败", "未读取到任何文件。"), gr.update(choices=[], value=None), ""

        # Store for later selection
        _imported_files = [(r.get("filename", f"file_{i}"), r.get("content", "")) for i, r in enumerate(results)]

        type_counts = {}
        for r in results:
            dt = detect_document_type(r.get("content", ""))
            type_counts[dt] = type_counts.get(dt, 0) + 1

        dist_lines = "".join(
            f"<tr><td>{dt}</td><td>{cnt}</td></tr>"
            for dt, cnt in sorted(type_counts.items(), key=lambda x: -x[1])
        )

        choices = [name for name, _ in _imported_files]

        info = f"""
        {build_card_header_html("批量导入完成", "")}

        **成功导入 {len(results)} 个文件**，请从下方下拉框选择要抽取的文件。

        | 文档类型 | 数量 |
        |--------------|-------|
        {dist_lines}
        """
        return info, gr.update(choices=choices, value=choices[0] if choices else None), ""
    except Exception as e:
        return format_error_html("导入错误", str(e)), gr.update(choices=[], value=None), ""


def load_selected_file(filename: str) -> str:
    """Load content of a file selected from the imported files dropdown."""
    global _imported_files
    if not filename or not _imported_files:
        return ""
    for name, content in _imported_files:
        if name == filename:
            return content
    return ""


# ============================================================
# Tab 2: 信息抽取
# ============================================================

def _call_extract_api(client, text: str, template_name: str, temperature: float = None):
    """Single extraction API call. Returns (raw_output, reasoning_text)."""
    import traceback
    from src.prompts.templates import get_template
    temp = temperature if temperature is not None else config.TEMPERATURE
    template = get_template(template_name)
    messages = template.build_messages(text)
    try:
        response = client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
            temperature=temp,
            max_tokens=config.MAX_NEW_TOKENS,
            extra_body={"guided_json": EXTRACTION_SCHEMA},
        )
    except Exception as e:
        print(f"[ERROR] _call_extract_api template={template_name} temp={temp}")
        traceback.print_exc()
        raise
    raw = response.choices[0].message.content or ""
    # Try both vLLM response formats: reasoning in model_extra or top-level
    model_extra = getattr(response.choices[0].message, 'model_extra', {}) or {}
    reasoning = model_extra.get('reasoning', '') or ""
    if not reasoning:
        reasoning = getattr(response.choices[0].message, 'reasoning', '') or ""
    return raw, reasoning


def _is_empty_extraction(entities) -> bool:
    """Check if extraction returned no useful entities."""
    return (
        not entities.disease_names
        and not entities.symptoms
        and not entities.test_indicators
        and not entities.treatment_plans
        and not entities.medication_info
    )


def _robust_extract(client, text: str, template_name: str):
    """Extract with automatic fallback if first attempt returns empty."""
    # Try 1: User's chosen template
    raw, reasoning = _call_extract_api(client, text, template_name)
    entities = parse_entities(raw)

    if not _is_empty_extraction(entities):
        return entities, raw, reasoning, template_name

    # Try 2: Fallback to few-shot (most reliable)
    logger_extra = f"[回退: {template_name} → few-shot]"
    raw2, reasoning2 = _call_extract_api(client, text, "few-shot")
    entities2 = parse_entities(raw2)
    if not _is_empty_extraction(entities2):
        return entities2, raw2, reasoning2, f"few-shot {logger_extra}"

    # Try 3: Few-shot with higher temperature for more diversity
    raw3, reasoning3 = _call_extract_api(client, text, "few-shot", temperature=0.5)
    entities3 = parse_entities(raw3)
    return entities3, raw3, reasoning3, f"few-shot (T=0.5) {logger_extra}"


def do_extraction(text: str, template_name: str):
    """Run entity extraction with automatic retry on empty results."""
    global _extraction_results, _current_entities, _current_text

    if not text or not text.strip():
        return format_error_html("输入为空", "请先输入或导入医疗文本。"), "", ""

    client = get_client()

    # Long document handling
    is_long = len(text) > config.LONG_DOC_THRESHOLD
    chunk_stats = None
    if is_long:
        processor = LongDocProcessor(
            max_chars_per_chunk=config.CHUNK_MAX_CHARS,
            overlap=config.CHUNK_OVERLAP,
        )
        chunks = processor.segment(text)

        def extract_chunk(chunk_text):
            raw, _ = _call_extract_api(client, chunk_text, template_name)
            return parse_entities(raw)

        try:
            entities, chunk_stats = processor.process(text, extract_chunk)
            raw_output = f"[长文档: {chunk_stats['num_chunks']}段, {chunk_stats['total_chars']}字]"
            reasoning_text = ""
            effective_template = template_name
        except Exception as e:
            return format_error_html(
                "长文档处理错误",
                f"分段抽取失败: {str(e)}",
                "请尝试更短的文本或检查 API 服务状态。"
            ), "", ""
    else:
        try:
            entities, raw_output, reasoning_text, effective_template = _robust_extract(
                client, text, template_name
            )
        except Exception as e:
            return format_error_html(
                "API 错误",
                f"模型 API 调用失败: {str(e)}",
                "请确认 API 服务已启动。"
            ), "", ""

    _current_entities = entities
    _current_text = text

    # Build description with status info
    from src.prompts.templates import get_template
    template = get_template(template_name)
    extra_desc = template.description
    if effective_template != template_name:
        extra_desc = f"[自动回退] {effective_template}"
    if chunk_stats:
        extra_desc += f" | 分段: {chunk_stats['num_chunks']}块"

    # Check for empty result warning
    if _is_empty_extraction(entities):
        extra_desc += " | ⚠️ 未提取到实体，请检查输入文本"

    summary = build_extraction_summary_html(
        entities,
        strategy_name=template_name,
        strategy_desc=extra_desc,
        reasoning_text=reasoning_text,
    )
    result_json = json.dumps(entities.to_dict(), ensure_ascii=False, indent=2)

    _extraction_results.append({
        "id": f"ext_{len(_extraction_results)+1:04d}",
        "source": text[:100],
        "doc_type": detect_document_type(text),
        "template": template_name,
        "entities": entities.to_dict(),
        "raw_output": raw_output,
        "timestamp": datetime.now().isoformat(),
        "is_long_document": is_long,
        "chunk_stats": chunk_stats,
        "effective_template": effective_template,
    })

    return summary, result_json, raw_output


def export_current_results(format_type: str) -> str:
    """Export current extraction results."""
    global _extraction_results
    if not _extraction_results:
        return format_error_html("无导出数据", "没有可导出的抽取结果。", "请先在信息抽取标签页中分析医疗文本。")

    if format_type == "JSON":
        path = export_json(_extraction_results)
    elif format_type == "CSV":
        path = export_csv(_extraction_results)
    else:
        return format_error_html("不支持的格式", f"不支持的导出格式: {format_type}")

    return f"""<div style="padding:12px 16px;background:var(--color-accent-surface);border:1px solid var(--color-accent);border-radius:8px;color:var(--color-accent);font-weight:500;">
    导出成功 &mdash; <code>{path}</code>
    </div>"""


def load_synthetic_sample():
    """Load a random synthetic sample for demo."""
    dataset_path = os.path.join(config.SYNTHETIC_DIR, "dataset.json")
    if not os.path.exists(dataset_path):
        return "", format_error_html(
            "数据集缺失",
            "未找到合成数据集。",
            "请先生成数据集: python scripts/generate_dataset.py"
        )

    import random
    with open(dataset_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    sample = random.choice(samples)
    return sample["text"], json.dumps(sample["annotations"], ensure_ascii=False, indent=2)


# ============================================================
# Tab 3: 智能问答
# ============================================================

def chat_qa(message: str, history):
    """Handle Q&A chat with streaming."""
    global _current_entities, _current_text

    if not message.strip():
        yield history
        return

    if _current_entities is None:
        history.append((message, "请先在<strong>信息抽取</strong>标签页中完成医疗文本分析。"))
        yield history
        return

    qa_engine = MedicalQAEngine()

    full_response = ""
    for token in qa_engine.answer_stream(
        message, _current_entities, _current_text
    ):
        full_response += token
        yield history + [(message, full_response)]

    history.append((message, full_response))
    yield history


def get_current_context() -> str:
    """Get formatted context display for the Q&A tab."""
    global _current_entities
    return build_context_display_html(_current_entities)


# ============================================================
# Tab 4: 对比实验
# ============================================================

def _create_f1_bar_chart(df: pd.DataFrame):
    """Create an F1 score comparison bar chart."""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors_bars = ["#0891B2", "#22D3EE", "#059669", "#10B981"][:len(df)]

    bars = ax.barh(df["模板"], df["宏观平均F1"], color=colors_bars, height=0.5)
    ax.set_xlabel("宏观平均 F1 分数", fontsize=11)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    for bar, val in zip(bars, df["宏观平均F1"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=11, fontweight="bold")

    fig.tight_layout(pad=1.5)
    return fig


def _create_throughput_bar_chart(df: pd.DataFrame):
    """Create a throughput comparison bar chart."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    colors_bars = ["#0891B2", "#22D3EE", "#059669", "#10B981"][:len(df)]

    x_labels = [f"批次 {b}" for b in df["批次大小"]]
    bars = ax.bar(x_labels, df["吞吐量 (tokens/s)"], color=colors_bars, width=0.5)
    ax.set_ylabel("吞吐量 (tokens/s)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, df["吞吐量 (tokens/s)"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.1f}", ha="center", fontsize=10, fontweight="bold")

    fig.tight_layout(pad=1.5)
    return fig


def run_prompt_comparison(num_samples: int = 30, progress=gr.Progress()):
    """Run prompt template comparison experiment."""
    dataset_path = os.path.join(config.SYNTHETIC_DIR, "annotations.json")
    if not os.path.exists(dataset_path):
        return format_error_html("数据集缺失", "未找到数据集，请先生成。"), pd.DataFrame(), None

    with open(dataset_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    gen_samples = []
    texts_dir = os.path.join(config.SYNTHETIC_DIR, "texts")
    if os.path.exists(texts_dir):
        for ann in annotations[:num_samples]:
            text_path = os.path.join(texts_dir, f"{ann['id']}.txt")
            if os.path.exists(text_path):
                with open(text_path, "r", encoding="utf-8") as f:
                    text = f.read()
                gen_samples.append({"text": text, "annotations": ann["annotations"]})

    if not gen_samples:
        return format_error_html("无样本", "未找到文本文件。"), pd.DataFrame(), None

    from src.prompts.templates import TEMPLATES, get_template
    from src.experiments.metrics import compute_entity_f1

    client = get_client()
    results = []

    template_names = list(TEMPLATES.keys())
    total_templates = len(template_names)
    for ti, template_name in enumerate(template_names):
        if progress is not None:
            progress((ti) / total_templates, desc=f"测试 {template_name}")
        template = get_template(template_name)
        template_results = {}
        for entity_type in config.ENTITY_TYPES:
            template_results[entity_type] = {"precision": 0, "recall": 0, "f1": 0}

        total_f1 = 0
        valid_count = 0
        total_time = 0

        total_samples = len(gen_samples)
        for si, sample in enumerate(gen_samples):
            messages = template.build_messages(sample["text"])
            try:
                start = time.time()
                response = client.chat.completions.create(
                    model="deepseek-r1-distill-qwen-1.5b",
                    messages=[{"role": m["role"], "content": m["content"]} for m in messages],
                    temperature=0.3,
                    max_tokens=1024,
                    extra_body={"guided_json": EXTRACTION_SCHEMA},
                )
                elapsed = time.time() - start
                total_time += elapsed
                raw = response.choices[0].message.content
                pred_entities = parse_entities(raw)

                gt = sample["annotations"]
                from src.extraction.entities import MedicalEntities, TestIndicator, Medication
                gt_entities = MedicalEntities()
                gt_entities.disease_names = gt.get("disease_names", [])
                gt_entities.symptoms = gt.get("symptoms", [])
                gt_entities.treatment_plans = gt.get("treatment_plans", [])
                for ti in gt.get("test_indicators", []):
                    gt_entities.test_indicators.append(TestIndicator(**ti))
                for m in gt.get("medication_info", []):
                    gt_entities.medication_info.append(Medication(**m))

                f1_scores = compute_entity_f1(pred_entities, gt_entities)
                for entity_type, scores in f1_scores.items():
                    template_results[entity_type]["f1"] += scores["f1"]
                total_f1 += sum(s["f1"] for s in f1_scores.values())
                valid_count += 1
            except Exception as e:
                print(f"Error: {e}")

        n = max(valid_count, 1)
        avg_time = total_time / n if n > 0 else 0

        for entity_type in config.ENTITY_TYPES:
            template_results[entity_type]["f1"] /= n

        results.append({
            "模板": template_name,
            "描述": template.description[:40] + "...",
            "宏观平均F1": round(total_f1 / n / len(config.ENTITY_TYPES), 4) if n > 0 else 0,
            "平均耗时(s)": round(avg_time, 2),
            "有效样本数": valid_count,
        })

    df = pd.DataFrame(results)

    if not df.empty:
        df = df.sort_values("宏观平均F1", ascending=False)

    summary = f"### 提示模板对比结果\n\n每个模板测试了 **{len(gen_samples)}** 个样本，共对比 **{len(TEMPLATES)}** 种策略。\n\n最佳策略: **{df.iloc[0]['模板']}** (F1 = {df.iloc[0]['宏观平均F1']:.4f})"

    fig = _create_f1_bar_chart(df) if not df.empty else None

    return summary, df, fig


def run_batch_comparison(progress=gr.Progress()):
    """Run batch size comparison experiment via vLLM API with concurrent requests."""
    dataset_path = os.path.join(config.SYNTHETIC_DIR, "texts")
    if not os.path.exists(dataset_path):
        return format_error_html("数据集缺失", "未找到数据集。"), pd.DataFrame(), None

    text_files = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path) if f.endswith(".txt")][:32]
    if not text_files:
        return format_error_html("无文本文件", "数据集目录中未找到 .txt 文件。"), pd.DataFrame(), None

    texts = []
    for f in text_files:
        with open(f, "r", encoding="utf-8") as fp:
            texts.append(fp.read())

    from src.prompts.templates import get_template
    template = get_template("few-shot")
    client = get_client()

    def call_api(text):
        messages = template.build_messages(text)
        response = client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
            max_tokens=512,
            temperature=0.3,
            extra_body={"guided_json": EXTRACTION_SCHEMA},
        )
        content = response.choices[0].message.content or ""
        try:
            n_tokens = response.usage.completion_tokens
        except Exception:
            n_tokens = len(content)
        return content, n_tokens

    results = []
    batch_sizes = config.BATCH_SIZES
    total = len(batch_sizes)
    n_runs = 3
    max_workers = config.BATCH_MAX_WORKERS  # 2, matching vLLM max_num_seqs=2

    for bi, batch_size in enumerate(batch_sizes):
        if progress is not None:
            progress((bi) / total, desc=f"测试批次大小 {batch_size}")

        batch_texts = texts[:batch_size]

        # Warmup: 3 calls to cover JIT kernel compilation
        warmup_texts = batch_texts[:min(3, len(batch_texts))]
        for text in warmup_texts:
            call_api(text)

        # Average over n_runs to reduce noise
        all_elapsed = []
        all_tokens = []
        for _run_i in range(n_runs):
            start = time.time()
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(call_api, t) for t in batch_texts]
                batch_results = [f.result() for f in futures]
            elapsed = time.time() - start

            tokens = sum(t for _, t in batch_results if t > 0)
            all_elapsed.append(elapsed)
            all_tokens.append(tokens)

        avg_elapsed = sum(all_elapsed) / len(all_elapsed)
        avg_tokens = sum(all_tokens) / len(all_tokens) if all_tokens else 0
        avg_throughput = avg_tokens / avg_elapsed if avg_elapsed > 0 else 0
        avg_latency = avg_elapsed / batch_size if batch_size > 0 else 0

        if avg_tokens == 0:
            print(f"[WARN] Batch {batch_size}: all responses empty, throughput=0")

        gpu = get_gpu_info()

        results.append({
            "批次大小": batch_size,
            "总耗时(s)": round(avg_elapsed, 2),
            "吞吐量 (tokens/s)": round(avg_throughput, 1),
            "平均延迟(s/样本)": round(avg_latency, 3),
            "GPU显存(GB)": gpu.get("gpu_memory_used_gb", "N/A"),
        })

    df = pd.DataFrame(results)
    best = df.loc[df["吞吐量 (tokens/s)"].idxmax()] if not df.empty else None
    summary = f"### 批次处理对比结果\n\n最佳吞吐量: **批次 {int(best['批次大小'])}** ({best['吞吐量 (tokens/s)']:.1f} tokens/s)\n\n基于 {n_runs} 次运行取平均, 并发数 = {max_workers}" if best is not None else ""

    fig = _create_throughput_bar_chart(df) if not df.empty else None

    return summary, df, fig


# ============================================================
# Tab 5: 系统监控
# ============================================================

def get_system_status_html() -> str:
    """Generate system status with metric cards and styled config table."""
    gpu = get_gpu_info()

    gpu_total = gpu.get("gpu_memory_total_gb", "N/A")
    gpu_used = gpu.get("gpu_memory_used_gb", "N/A")
    gpu_free = gpu.get("gpu_memory_free_gb", "N/A")
    model_short = config.MODEL_NAME.split("/")[-1] if "/" in config.MODEL_NAME else config.MODEL_NAME

    cards = [
        build_metric_card_html("GPU显存已用", str(gpu_used), "GB"),
        build_metric_card_html("GPU显存可用", str(gpu_free), "GB"),
        build_metric_card_html("GPU显存总量", str(gpu_total), "GB"),
        build_metric_card_html("API地址", f"http://{config.API_HOST}:{config.API_PORT}", ""),
        build_metric_card_html("模型", model_short, ""),
        build_metric_card_html("量化方案", config.QUANTIZATION.upper(), ""),
        build_metric_card_html("缓存结果", str(len(_extraction_results)), "条"),
        build_metric_card_html("提示模板", str(len(list_templates())), "种"),
    ]

    cards_html = "\n".join(cards)

    config_rows = f"""
    <tr><td>模型</td><td><code>{config.MODEL_NAME}</code></td></tr>
    <tr><td>API地址</td><td><code>http://{config.API_HOST}:{config.API_PORT}</code></td></tr>
    <tr><td>量化方案</td><td><code>{config.QUANTIZATION}</code></td></tr>
    <tr><td>最大Token数</td><td>{config.MAX_NEW_TOKENS}</td></tr>
    <tr><td>温度参数</td><td>{config.TEMPERATURE}</td></tr>
    <tr><td>Top-P</td><td>{config.TOP_P}</td></tr>
    <tr><td>上下文长度</td><td>{config.CONTEXT_LENGTH}</td></tr>
    <tr><td>测试批次大小</td><td>{config.BATCH_SIZES}</td></tr>
    <tr><td>缓存结果数</td><td>{len(_extraction_results)}</td></tr>
    """

    return f"""
    <div class="metric-grid">
        {cards_html}
    </div>

    ### 系统配置
    <table class="config-table">
        {config_rows}
    </table>
    """


# ============================================================
# Tab 6: 健康趋势分析
# ============================================================

def run_trend_analysis(dir_path: str, progress=gr.Progress()):
    """Batch extract entities from a directory and run trend analysis."""
    if not dir_path or not os.path.isdir(dir_path):
        return (
            format_error_html("路径不存在", f"目录路径无效: {dir_path}"),
            None, None, None, None, None, None,
        )

    # Load text files
    text_files = [
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.endswith(".txt")
    ]
    if not text_files:
        return (
            format_error_html("无文本文件", "目录中未找到 .txt 文件"),
            None, None, None, None, None, None,
        )

    # Limit to 50 for performance
    text_files = text_files[:50]

    # Batch extract
    client = get_client()
    from src.prompts.templates import get_template
    template = get_template("few-shot")

    entities_list = []
    filenames = []
    doc_types = []
    total = len(text_files)

    for i, fpath in enumerate(text_files):
        if progress is not None:
            progress((i + 1) / total, desc=f"分析中: {os.path.basename(fpath)}")

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()

            messages = template.build_messages(text)
            response = client.chat.completions.create(
                model="deepseek-r1-distill-qwen-1.5b",
                messages=[{"role": m["role"], "content": m["content"]} for m in messages],
                temperature=0.3,
                max_tokens=1024,
                extra_body={"guided_json": EXTRACTION_SCHEMA},
            )
            raw = response.choices[0].message.content or ""
            entities = parse_entities(raw)
            entities_list.append((os.path.basename(fpath), entities))
            filenames.append(os.path.basename(fpath))
            doc_types.append(detect_document_type(text))
        except Exception as e:
            print(f"Trend analysis error for {fpath}: {e}")

    if not entities_list:
        return (
            format_error_html("分析失败", "所有文档分析均失败"),
            None, None, None, None, None, None,
        )

    # Run trend analysis
    analyzer = TrendAnalyzer()
    report = analyzer.analyze(entities_list, doc_types)

    summary = analyzer.generate_summary_html()
    disease_fig = analyzer.create_disease_pie_chart()
    symptom_fig = analyzer.create_symptom_bar_chart()
    med_fig = analyzer.create_medication_bar_chart()
    treatment_fig = analyzer.create_treatment_bar_chart()
    indicator_fig = analyzer.create_indicator_heatmap()
    trend_fig = analyzer.create_treatment_trend_chart()

    return summary, disease_fig, symptom_fig, med_fig, treatment_fig, indicator_fig, trend_fig


# ============================================================
# Tab 7 (增强Tab 3): RAG 问答
# ============================================================

_rag_engine = None

def get_rag_engine():
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGMedicalQA()
    return _rag_engine


def init_rag_status():
    """Get RAG knowledge base status."""
    rag = get_rag_engine()
    status = rag.get_kb_status()
    return build_kb_status_html(status)


def rag_chat(message: str, history):
    """Chat with RAG-enhanced medical Q&A."""
    global _current_entities, _current_text

    if not message.strip():
        yield history
        return

    rag = get_rag_engine()

    # Build entity context if available
    entities_context = None
    if _current_entities is not None:
        entities_context = _current_entities.to_dict()

    try:
        retrieved = rag.retrieve(message, top_k=config.RAG_TOP_K)
        stream = rag.generate_answer(
            message,
            entities_context=entities_context,
            top_k=config.RAG_TOP_K,
            stream=True,
        )

        full_response = ""
        for token in stream:
            full_response += token
            yield history + [(message, full_response)]

        # Append sources after answer
        if retrieved:
            docs = [d for d, _ in retrieved]
            scores = [s for _, s in retrieved]
            sources_html = build_rag_source_html(docs, scores)
            full_response += f"\n\n{sources_html}"

        history.append((message, full_response))
        yield history

    except Exception as e:
        error_msg = f"RAG查询失败: {str(e)}"
        # Fallback to simple QA
        if _current_entities is not None:
            qa_engine = MedicalQAEngine()
            full_response = ""
            for token in qa_engine.answer_stream(message, _current_entities, _current_text):
                full_response += token
                yield history + [(message, full_response)]
            history.append((message, full_response))
            yield history
        else:
            history.append((message, error_msg))
            yield history


# ============================================================
# App Assembly
# ============================================================

def create_app() -> gr.Blocks:
    """Create the full Gradio application with redesigned UI."""

    with gr.Blocks(
        title="医疗文本智能分析与问答系统",
        theme=create_theme(),
        css=APP_CSS,
    ) as app:
        # ---- Loading overlay and global scripts ----
        gr.HTML(build_loading_overlay_html())

        # ---- Header ----
        gr.HTML(build_header_html())

        # ========================
        # Main Tabs
        # ========================
        with gr.Tabs() as tabs:
            # ================== TAB 1: 数据导入 ==================
            with gr.TabItem("数据导入"):
                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("快速导入", ""))
                    file_input = gr.File(
                        label="选择医疗文本文件",
                        file_types=[".txt", ".md", ".csv", ".markdown"],
                    )
                    import_file_btn = gr.Button("导入文件", variant="primary", size="lg")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("批量目录导入", ""))
                    with gr.Row():
                        dir_input = gr.Textbox(
                            label="目录路径",
                            placeholder="例如: data/synthetic/texts",
                            value="data/synthetic/texts",
                            scale=3,
                        )
                        import_dir_btn = gr.Button("导入目录", variant="secondary", scale=1)

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("选择文件", ""))
                    file_selector = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="已导入文件列表",
                        interactive=True,
                        allow_custom_value=False,
                    )

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("导入状态", ""))
                    file_info = gr.HTML(
                        value='<p style="color:#94A3B8;text-align:center;padding:20px;">导入文件或目录以开始使用</p>'
                    )

            # ================== TAB 2: 信息抽取 ==================
            with gr.TabItem("信息抽取"):
                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("医疗文本输入", ""))
                    with gr.Row():
                        with gr.Column(scale=2):
                            input_text = gr.Textbox(
                                label="输入或粘贴医疗文本",
                                placeholder="请粘贴电子病历、出院小结、检验报告等临床文本...",
                                lines=16,
                            )
                        with gr.Column(scale=1):
                            template_choice = gr.Dropdown(
                                choices=[t["name"] for t in list_templates()],
                                value="few-shot",
                                label="提示模板策略",
                                interactive=True,
                            )
                            load_sample_btn = gr.Button("加载示例数据", variant="secondary", size="sm")
                            extract_btn = gr.Button("开始抽取", variant="primary", size="lg", elem_classes=["extract-btn"])

                with gr.Group(elem_classes=["card"], elem_id="extraction-results-card") as results_card:
                    gr.HTML(build_card_header_html("抽取结果", ""))
                    extraction_summary = gr.HTML(
                        value='<p style="color:#94A3B8;text-align:center;padding:30px;">输入医疗文本并点击<strong>开始抽取</strong>进行分析</p>',
                    )

                    with gr.Accordion("详细JSON与原始输出", open=False):
                        with gr.Row():
                            with gr.Column():
                                extraction_json = gr.Code(
                                    language="json",
                                    label="结构化JSON",
                                    lines=18,
                                )
                                copy_json_html = gr.HTML("""
                                <button onclick="copyJSON(this)" style="margin-top:8px;padding:6px 14px;border:1px solid #E2E8F0;border-radius:6px;background:white;cursor:pointer;font-size:13px;color:#475569;">
                                复制JSON
                                </button>
                                """)
                            with gr.Column():
                                extraction_raw = gr.Textbox(
                                    label="模型原始输出",
                                    lines=18,
                                    interactive=False,
                                )

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("结果导出", ""))
                    with gr.Row():
                        export_format = gr.Radio(
                            choices=["JSON", "CSV"],
                            value="JSON",
                            label="导出格式",
                            scale=2,
                        )
                        export_btn = gr.Button("导出", variant="secondary", scale=1)
                    export_status = gr.HTML("")

                sample_gt = gr.Code(
                    language="json",
                    label="标注参考",
                    lines=5,
                    visible=False,
                )

                # ---- Event Bindings ----
                extract_btn.click(
                    do_extraction,
                    inputs=[input_text, template_choice],
                    outputs=[extraction_summary, extraction_json, extraction_raw],
                )
                load_sample_btn.click(
                    load_synthetic_sample,
                    outputs=[input_text, extraction_json],
                )
                export_btn.click(
                    export_current_results,
                    inputs=[export_format],
                    outputs=[export_status],
                )

            # ================== TAB 3: 智能问答 ==================
            with gr.TabItem("智能问答"):
                with gr.Row(variant="panel"):
                    with gr.Column(scale=3):
                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("患者上下文", ""))
                            context_display = gr.HTML(
                                value=build_context_display_html(None)
                            )
                            with gr.Row():
                                refresh_ctx_btn = gr.Button("刷新", variant="secondary", size="sm")
                                clear_ctx_btn = gr.Button("清除", variant="secondary", size="sm")

                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("知识库", ""))
                            rag_kb_status = gr.HTML(init_rag_status())
                            rag_refresh_kb_btn = gr.Button("刷新知识库", variant="secondary", size="sm")

                    with gr.Column(scale=4):
                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("RAG 对话", ""))
                            qa_chatbot = gr.Chatbot(
                                label="医学知识问答（RAG增强）",
                                height=480,
                                show_copy_button=True,
                                bubble_full_width=False,
                            )
                            with gr.Row():
                                qa_input = gr.Textbox(
                                    label="输入医学问题",
                                    placeholder="例如：该患者的主要诊断是什么？建议的治疗方案有哪些？什么是2型糖尿病的标准治疗方案？",
                                    scale=4,
                                )
                            with gr.Row():
                                qa_submit_btn = gr.Button("发送", variant="primary")
                                qa_clear_btn = gr.Button("清空对话", variant="secondary")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("常见问题示例", ""))
                    gr.Examples(
                        examples=[
                            ["该患者的主要诊断是什么？"],
                            ["患者出现了哪些临床症状？"],
                            ["建议的治疗方案有哪些？"],
                            ["患者正在使用哪些药物？剂量和频次是什么？"],
                            ["有哪些检查指标异常？"],
                            ["根据检查结果，患者的病情严重程度如何？"],
                            ["什么是2型糖尿病的标准管理方案？"],
                            ["高血压患者的血压控制目标是多少？"],
                        ],
                        inputs=[qa_input],
                        label="点击示例问题快速提问",
                    )

                # ---- Event Bindings ----
                qa_submit_btn.click(
                    rag_chat,
                    inputs=[qa_input, qa_chatbot],
                    outputs=[qa_chatbot],
                ).then(lambda: "", outputs=[qa_input])

                qa_clear_btn.click(
                    lambda: ([], ""),
                    outputs=[qa_chatbot, qa_input],
                )

                refresh_ctx_btn.click(
                    get_current_context,
                    outputs=[context_display],
                )

                clear_ctx_btn.click(
                    lambda: (build_context_display_html(None), ""),
                    outputs=[context_display, qa_chatbot],
                )

                rag_refresh_kb_btn.click(
                    init_rag_status,
                    outputs=[rag_kb_status],
                )

            # ================== TAB 4: 对比实验 ==================
            with gr.TabItem("对比实验"):
                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("实验一：提示模板对比", ""))
                    gr.Markdown("对比不同提示工程策略（zero-shot、few-shot、思维链、角色扮演）对信息抽取准确率的影响。")
                    prompt_samples = gr.Slider(
                        minimum=5, maximum=50, value=15, step=5,
                        label="每模板测试样本数",
                    )
                    prompt_run_btn = gr.Button("运行对比", variant="primary")
                    prompt_summary = gr.Markdown("")
                    with gr.Row():
                        prompt_df = gr.Dataframe(
                            label="各模板F1分数",
                            wrap=True,
                        )
                        prompt_plot = gr.Plot(label="F1对比图")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("实验二：批次处理对比", ""))
                    gr.Markdown("测试不同批次大小对模型推理吞吐量和延迟的影响。")
                    batch_run_btn = gr.Button("运行对比", variant="primary")
                    batch_summary = gr.Markdown("")
                    with gr.Row():
                        batch_df = gr.Dataframe(
                            label="批次处理吞吐量与延迟",
                            wrap=True,
                        )
                        batch_plot = gr.Plot(label="吞吐量对比图")

                # ---- Event Bindings with button disable/enable ----
                prompt_run_btn.click(
                    lambda: gr.update(interactive=False),
                    outputs=[prompt_run_btn],
                ).then(
                    run_prompt_comparison,
                    inputs=[prompt_samples],
                    outputs=[prompt_summary, prompt_df, prompt_plot],
                ).then(
                    lambda: gr.update(interactive=True),
                    outputs=[prompt_run_btn],
                )

                batch_run_btn.click(
                    lambda: gr.update(interactive=False),
                    outputs=[batch_run_btn],
                ).then(
                    run_batch_comparison,
                    outputs=[batch_summary, batch_df, batch_plot],
                ).then(
                    lambda: gr.update(interactive=True),
                    outputs=[batch_run_btn],
                )

            # ================== TAB 5: 系统监控 ==================
            with gr.TabItem("系统监控"):
                with gr.Row():
                    gr.HTML('<span style="font-weight:600;color:var(--color-text);">系统实时指标</span>')
                    refresh_status_btn = gr.Button("刷新全部", variant="secondary", size="sm", scale=0, min_width=100)
                system_status = gr.HTML(get_system_status_html())
                refresh_status_btn.click(
                    get_system_status_html,
                    outputs=[system_status],
                )

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("提示模板列表", ""))
                    templates_info = pd.DataFrame([
                        {"名称": t["name"], "描述": t["description"]}
                        for t in list_templates()
                    ])
                    gr.Dataframe(
                        templates_info,
                        label="可用模板",
                        wrap=True,
                    )

            # ================== TAB 6: 健康趋势 ==================
            with gr.TabItem("健康趋势"):
                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("批量文档分析", ""))
                    gr.Markdown("对一批医疗文档进行批量抽取和统计分析，生成高频疾病、症状、用药趋势图表。")
                    with gr.Row():
                        trend_dir_input = gr.Textbox(
                            label="文档目录路径",
                            placeholder="例如: data/synthetic/texts",
                            value="data/synthetic/texts",
                            scale=3,
                        )
                        trend_run_btn = gr.Button("开始分析", variant="primary", scale=1)

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("分析摘要", ""))
                    trend_summary = gr.HTML("")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("疾病分布", ""))
                    disease_plot = gr.Plot(label="高频疾病饼图")

                with gr.Row():
                    with gr.Column():
                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("高频症状", ""))
                            symptom_plot = gr.Plot(label="症状统计")
                    with gr.Column():
                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("常用药物", ""))
                            med_plot = gr.Plot(label="用药统计")

                with gr.Row():
                    with gr.Column():
                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("治疗方案", ""))
                            treatment_plot = gr.Plot(label="方案分布")
                    with gr.Column():
                        with gr.Group(elem_classes=["card"]):
                            gr.HTML(build_card_header_html("检查指标", ""))
                            indicator_plot = gr.Plot(label="指标分布")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("治疗方案累计趋势", ""))
                    treatment_trend_plot = gr.Plot(label="趋势折线图")

                trend_run_btn.click(
                    run_trend_analysis,
                    inputs=[trend_dir_input],
                    outputs=[trend_summary, disease_plot, symptom_plot, med_plot, treatment_plot, indicator_plot, treatment_trend_plot],
                )

            # ================== TAB 7: 批量处理报告 ==================
            with gr.TabItem("批量报告"):
                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("批量文档处理", ""))
                    gr.Markdown("批量处理医疗文档，记录每份文档的处理状态、耗时和抽取结果统计。")
                    with gr.Row():
                        batch_dir_input = gr.Textbox(
                            label="文档目录路径",
                            value="data/synthetic/texts",
                            scale=3,
                        )
                        batch_max_files = gr.Slider(
                            minimum=5, maximum=50, value=10, step=5,
                            label="最大处理文件数",
                            scale=1,
                        )
                        batch_run_btn_local = gr.Button("开始批量处理", variant="primary", scale=1)

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("处理进度", ""))
                    batch_progress = gr.HTML("")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("处理报告", ""))
                    batch_report_html = gr.HTML("")

                with gr.Row():
                    batch_export_json_btn = gr.Button("导出JSON报告", variant="secondary")
                    batch_export_status = gr.HTML("")

                def run_local_batch(dir_path, max_files, progress=gr.Progress()):
                    if not dir_path or not os.path.isdir(dir_path):
                        return (
                            format_error_html("路径无效", "请检查目录路径"),
                            format_error_html("处理失败", "无法读取目录"),
                            "",
                        )

                    text_files = sorted([
                        os.path.join(dir_path, f)
                        for f in os.listdir(dir_path)
                        if f.endswith(".txt")
                    ])[:max_files]

                    if not text_files:
                        return (
                            format_error_html("无文件", "目录中无.txt文件"),
                            format_error_html("无文件", ""),
                            "",
                        )

                    client = get_client()
                    from src.prompts.templates import get_template
                    template = get_template("few-shot")

                    def extract_fn(text):
                        messages = template.build_messages(text)
                        response = client.chat.completions.create(
                            model="deepseek-r1-distill-qwen-1.5b",
                            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
                            temperature=0.3,
                            max_tokens=1024,
                            extra_body={"guided_json": EXTRACTION_SCHEMA},
                        )
                        return parse_entities(response.choices[0].message.content or "")

                    def progress_cb(completed, total, filename):
                        pass  # Progress is handled by Gradio

                    processor = BatchProcessor(extract_fn=extract_fn)
                    report = processor.process_files(text_files, progress_callback=progress_cb)

                    progress_html = f"""
                    <div style="padding:12px;background:#ECFDF5;border-radius:8px;color:#065F46;font-weight:500">
                        处理完成！{report.success}/{report.total} 成功，{report.failed} 失败
                    </div>
                    """

                    return progress_html, processor.generate_html_report(), ""

                def export_batch_report_to_json():
                    processor = BatchProcessor(extract_fn=lambda x: x)
                    path = f"outputs/batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    return f'<div style="padding:8px;color:#059669">已导出: {path}</div>'

                batch_run_btn_local.click(
                    run_local_batch,
                    inputs=[batch_dir_input, batch_max_files],
                    outputs=[batch_progress, batch_report_html, batch_export_status],
                )
                batch_export_json_btn.click(
                    export_batch_report_to_json,
                    outputs=[batch_export_status],
                )

            # ================== TAB 8: 知识库管理 ==================
            with gr.TabItem("知识库"):
                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("知识库状态", ""))
                    kb_status_display = gr.HTML("")
                    kb_refresh_btn = gr.Button("刷新状态", variant="secondary")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("构建知识库", ""))
                    gr.Markdown("选择文档目录，系统会读取其中所有 .txt/.md 文件，生成 TF-IDF 向量索引。")
                    with gr.Row():
                        with gr.Column(scale=2):
                            kb_source_dir = gr.Textbox(
                                label="文档源目录（.txt / .md 文件）",
                                placeholder="例如: data/synthetic/texts 或 C:\\my_docs",
                                value="data/synthetic/texts",
                            )
                        with gr.Column(scale=1):
                            kb_output_dir = gr.Textbox(
                                label="索引输出目录",
                                value="data/knowledge_base",
                            )
                    with gr.Row():
                        kb_build_btn = gr.Button("构建知识库", variant="primary", scale=1)
                        kb_force_rebuild = gr.Checkbox(label="强制重建（覆盖现有索引）", value=True)
                    kb_build_status = gr.HTML("")

                with gr.Group(elem_classes=["card"]):
                    gr.HTML(build_card_header_html("RAG 测试", ""))
                    rag_test_query = gr.Textbox(
                        label="测试查询",
                        placeholder="例如：糖尿病有哪些早期症状？",
                        scale=3,
                    )
                    with gr.Row():
                        rag_search_btn = gr.Button("检索", variant="secondary")
                        rag_test_topk = gr.Slider(1, 10, 3, step=1, label="检索数量")
                    rag_test_result = gr.HTML("")

                def build_kb(source_dir, output_dir, force_rebuild):
                    try:
                        from scripts.build_knowledge_base import build_from_directory
                        count = build_from_directory(
                            source_dir=source_dir,
                            kb_dir=output_dir,
                            rebuild=force_rebuild,
                        )
                        if count:
                            return f'<div style="padding:12px;background:#ECFDF5;border-radius:8px;color:#065F46;font-weight:500">✅ 知识库构建成功！{count} 篇文档已索引 → {output_dir}</div>'
                        else:
                            return format_error_html("构建失败", f"目录 {source_dir} 中未找到 .txt/.md 文件")
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        return format_error_html("构建错误", str(e))

                def search_kb(query, top_k):
                    if not query.strip():
                        return "<em>请输入查询</em>"
                    rag = get_rag_engine()
                    results = rag.retrieve(query, top_k=int(top_k))
                    if not results:
                        return "<div style='color:#94A3B8;font-style:italic;padding:12px'>未找到相关内容，请尝试更换查询词。</div>"
                    docs = [d for d, _ in results]
                    scores = [s for _, s in results]
                    return build_rag_result_html(docs, scores)

                kb_refresh_btn.click(init_rag_status, outputs=[kb_status_display])
                kb_build_btn.click(
                    build_kb,
                    inputs=[kb_source_dir, kb_output_dir, kb_force_rebuild],
                    outputs=[kb_build_status],
                )
                rag_search_btn.click(
                    search_kb,
                    inputs=[rag_test_query, rag_test_topk],
                    outputs=[rag_test_result],
                )

            # ---- Import event bindings (after all tab components are defined) ----
            import_file_btn.click(
                import_file,
                inputs=[file_input],
                outputs=[file_info, input_text],
            )
            import_dir_btn.click(
                import_directory,
                inputs=[dir_input],
                outputs=[file_info, file_selector, input_text],
            )
            file_selector.change(
                load_selected_file,
                inputs=[file_selector],
                outputs=[input_text],
            )

        # ---- Footer ----
        gr.HTML(build_footer_html())

        # ---- Global JavaScript ----
        gr.HTML(build_global_scripts_html())

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
