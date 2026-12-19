"""Batch document processing with status tracking, timing, and report generation."""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Callable, Dict, List, Optional

from src.utils.logger import setup_logger

logger = setup_logger("processing.batch")


class BatchStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class FileResult:
    filename: str
    status: BatchStatus
    elapsed_seconds: float = 0.0
    entity_counts: Dict[str, int] = field(default_factory=dict)
    error: str = ""
    doc_type: str = ""
    char_count: int = 0


@dataclass
class BatchReport:
    total: int = 0
    success: int = 0
    failed: int = 0
    total_time_seconds: float = 0.0
    avg_time_seconds: float = 0.0
    files: List[FileResult] = field(default_factory=list)
    generated_at: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["files"] = []
        for f in self.files:
            fd = asdict(f)
            fd["status"] = f.status.value
            d["files"].append(fd)
        return d

    def summary(self) -> str:
        return (
            f"Batch Report: {self.total} files, {self.success} success, "
            f"{self.failed} failed | Total: {self.total_time_seconds:.1f}s, "
            f"Avg: {self.avg_time_seconds:.2f}s/file"
        )


class BatchProcessor:
    """Process multiple medical documents with progress tracking and reporting."""

    def __init__(self, extract_fn: Callable[[str], object], max_workers: int = 2):
        """
        Args:
            extract_fn: Function that takes text and returns MedicalEntities.
            max_workers: Maximum concurrent workers for parallel processing.
        """
        self.extract_fn = extract_fn
        self.max_workers = max_workers
        self.report = BatchReport()

    def process_files(
        self,
        file_paths: List[str],
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        file_selector_fn: Optional[Callable[[str], str]] = None,
    ) -> BatchReport:
        """Process a batch of files sequentially (compatible with vLLM single-stream).

        Args:
            file_paths: List of absolute paths to text files.
            progress_callback: Optional callback(completed, total, current_filename).
            file_selector_fn: Optional fn to select specific content from file path.

        Returns:
            BatchReport with per-file results.
        """
        self.report = BatchReport(
            total=len(file_paths),
            generated_at=datetime.now().isoformat(),
        )
        start_time = time.time()

        for i, filepath in enumerate(file_paths):
            filename = os.path.basename(filepath)
            result = FileResult(
                filename=filename,
                status=BatchStatus.PROCESSING,
            )

            try:
                if file_selector_fn:
                    content = file_selector_fn(filepath)
                else:
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()

                if not content or not content.strip():
                    result.status = BatchStatus.SKIPPED
                    result.error = "Empty file"
                    self.report.files.append(result)
                    continue

                result.char_count = len(content)

                t0 = time.time()
                entities = self.extract_fn(content)
                elapsed = time.time() - t0

                result.elapsed_seconds = elapsed
                result.status = BatchStatus.SUCCESS
                result.entity_counts = {
                    "disease_names": len(getattr(entities, "disease_names", [])),
                    "symptoms": len(getattr(entities, "symptoms", [])),
                    "test_indicators": len(getattr(entities, "test_indicators", [])),
                    "treatment_plans": len(getattr(entities, "treatment_plans", [])),
                    "medication_info": len(getattr(entities, "medication_info", [])),
                }
                self.report.success += 1

            except Exception as e:
                result.status = BatchStatus.FAILED
                result.error = str(e)
                self.report.failed += 1
                logger.error(f"Batch processing failed for {filename}: {e}")

            self.report.files.append(result)

            if progress_callback:
                progress_callback(i + 1, len(file_paths), filename)

        self.report.total_time_seconds = time.time() - start_time
        n = max(self.report.success, 1)
        self.report.avg_time_seconds = self.report.total_time_seconds / n

        logger.info(self.report.summary())
        return self.report

    def generate_html_report(self) -> str:
        """Generate an HTML summary of the batch processing report."""
        r = self.report
        if not r.files:
            return "<p>No files processed.</p>"

        status_colors = {
            "success": "#059669", "failed": "#DC2626",
            "skipped": "#94A3B8", "processing": "#0891B2",
        }

        rows = []
        for f in r.files:
            color = status_colors.get(f.status.value, "#94A3B8")
            counts_str = " | ".join(
                f"{k.split('_')[0]}: {v}"
                for k, v in f.entity_counts.items()
            ) if f.status == BatchStatus.SUCCESS else "-"
            rows.append(
                f"<tr>"
                f"<td>{f.filename}</td>"
                f"<td style='color:{color};font-weight:600'>{f.status.value}</td>"
                f"<td>{f.elapsed_seconds:.1f}s</td>"
                f"<td>{counts_str}</td>"
                f"<td style='color:#DC2626;font-size:12px'>{f.error}</td>"
                f"</tr>"
            )

        return f"""
        <div style="padding:12px 0">
            <div style="display:flex;gap:20px;margin-bottom:16px;flex-wrap:wrap">
                <div style="background:var(--color-accent-surface, #E0F2FE);padding:12px 16px;border-radius:8px">
                    <div style="font-size:12px;color:var(--color-text-sub)">总文件数</div>
                    <div style="font-size:24px;font-weight:700">{r.total}</div>
                </div>
                <div style="background:#ECFDF5;padding:12px 16px;border-radius:8px">
                    <div style="font-size:12px;color:#065F46">成功</div>
                    <div style="font-size:24px;font-weight:700;color:#059669">{r.success}</div>
                </div>
                <div style="background:#FEF2F2;padding:12px 16px;border-radius:8px">
                    <div style="font-size:12px;color:#991B1B">失败</div>
                    <div style="font-size:24px;font-weight:700;color:#DC2626">{r.failed}</div>
                </div>
                <div style="background:var(--color-surface, #F8FAFC);padding:12px 16px;border-radius:8px">
                    <div style="font-size:12px;color:var(--color-text-sub)">总耗时</div>
                    <div style="font-size:24px;font-weight:700">{r.total_time_seconds:.1f}s</div>
                </div>
                <div style="background:var(--color-surface, #F8FAFC);padding:12px 16px;border-radius:8px">
                    <div style="font-size:12px;color:var(--color-text-sub)">平均耗时</div>
                    <div style="font-size:24px;font-weight:700">{r.avg_time_seconds:.2f}s</div>
                </div>
            </div>
            <table style="width:100%;border-collapse:collapse;font-size:13px">
                <thead>
                    <tr style="background:var(--color-surface-sub, #F1F5F9)">
                        <th style="padding:8px;text-align:left">文件名</th>
                        <th style="padding:8px;text-align:left">状态</th>
                        <th style="padding:8px;text-align:left">耗时</th>
                        <th style="padding:8px;text-align:left">实体统计</th>
                        <th style="padding:8px;text-align:left">错误</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(rows)}
                </tbody>
            </table>
            <p style="color:var(--color-text-sub);font-size:12px;margin-top:8px">
                生成时间: {r.generated_at}
            </p>
        </div>
        """

    def export_report_json(self, filepath: str = None) -> str:
        """Export batch report as JSON file."""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"outputs/batch_report_{timestamp}.json"

        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.report.to_dict(), f, ensure_ascii=False, indent=2)

        return filepath
