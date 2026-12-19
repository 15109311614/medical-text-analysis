"""Health trend analysis module for batch medical document analysis.

Generates statistical summaries and visualizations for disease frequency,
symptom co-occurrence, medication patterns, and treatment distribution.
"""

import io
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

from src.extraction.entities import MedicalEntities
from src.utils.logger import setup_logger

logger = setup_logger("analysis.trend")

# 中文字体自动适配：扫描系统已安装字体，匹配常见中文字体名
# 优先级：黑体 > 微软雅黑 > 宋体 > Noto Sans CJK > 文泉驿
_chinese_fonts = [f.name for f in fm.fontManager.ttflist if any(
    keyword in f.name.lower()
    for keyword in ['simhei', 'yahei', 'microsoft', 'simsun', 'songti', 'heiti',
                     'noto sans cjk', 'wenquanyi']
)]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [_chinese_fonts[0], 'DejaVu Sans']
else:
    # 写死 fallback 名称——如果系统没装中文字体可能渲染为方块
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 防止负号显示为方块


@dataclass
class TrendReport:
    """趋势分析报告——存储批量文档所有统计结果。

    字段说明：
    - *_frequency: 各实体类型的出现次数 Counter
    - indicator_stats: {指标名: {mean, std, min, max, count}}，基于抽取值计算的统计量
    - symptom_cooccurrence: 症状共现对计数 {(症状A, 症状B): 次数}，用于后续共现网络图
    - doc_type_distribution: 文档类型分布计数（如门诊/出院小结/检验报告）
    - treatment_per_doc: 逐文档的治疗方案列表，用于累计趋势折线图
    - total_documents / documents_with_diagnosis: 文档总数 / 有诊断的文档数
    """
    disease_frequency: Counter = field(default_factory=Counter)
    symptom_frequency: Counter = field(default_factory=Counter)
    medication_frequency: Counter = field(default_factory=Counter)
    treatment_frequency: Counter = field(default_factory=Counter)
    indicator_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    symptom_cooccurrence: Dict[Tuple[str, str], int] = field(default_factory=dict)
    doc_type_distribution: Counter = field(default_factory=Counter)
    treatment_per_doc: List[List[str]] = field(default_factory=list)
    total_documents: int = 0
    documents_with_diagnosis: int = 0


class TrendAnalyzer:
    """Analyze health trends from a batch of extracted medical entities."""

    def __init__(self):
        self.report = TrendReport()

    def analyze(
        self,
        documents: List[Tuple[str, MedicalEntities]],
        doc_types: Optional[List[str]] = None,
    ) -> TrendReport:
        """对一批已抽取的文档进行统计分析。

        处理逻辑：
        1. 遍历每篇文档的 MedicalEntities
        2. 统计疾病/症状/用药/治疗的词频（Counter）
        3. 解析检查指标数值（正则去除非数字字符），收集所有数值用于后续统计
        4. 计算症状共现对（两两组合 C(n,2)，有序存储确保查询一致性）
        5. 逐文档记录治疗方案序列，用于累计趋势折线图
        6. 用 numpy 计算每个指标的 mean/std/min/max

        Args:
            documents: [(doc_id, MedicalEntities), ...] 元组列表
            doc_types: 可选的文档类型标签列表，与 documents 一一对应

        Returns:
            填充完整的 TrendReport
        """
        self.report = TrendReport()
        self.report.total_documents = len(documents)

        for i, (doc_id, entities) in enumerate(documents):
            if entities.disease_names:
                self.report.documents_with_diagnosis += 1

            for d in entities.disease_names:
                self.report.disease_frequency[d.strip()] += 1

            for s in entities.symptoms:
                self.report.symptom_frequency[s.strip()] += 1

            for m in entities.medication_info:
                self.report.medication_frequency[m.name.strip()] += 1

            for t in entities.treatment_plans:
                self.report.treatment_frequency[t.strip()] += 1

            # 解析检查指标数值：正则去除单位等非数字字符后转 float
            for ti in entities.test_indicators:
                name = ti.name.strip()
                if name not in self.report.indicator_stats:
                    self.report.indicator_stats[name] = {"values": []}
                try:
                    val = float(re.sub(r'[^\d.]', '', str(ti.value)))
                    self.report.indicator_stats[name].setdefault("raw_values", []).append(val)
                except (ValueError, TypeError):
                    pass  # 无法解析的值静默跳过（如"阴性""正常"等定性描述）

            # 症状共现矩阵：计算每篇文档中所有症状的两两组合
            symptoms = [s.strip() for s in entities.symptoms]
            for a in range(len(symptoms)):
                for b in range(a + 1, len(symptoms)):
                    pair = tuple(sorted([symptoms[a], symptoms[b]]))
                    self.report.symptom_cooccurrence[pair] = (
                        self.report.symptom_cooccurrence.get(pair, 0) + 1
                    )

            if doc_types and i < len(doc_types):
                self.report.doc_type_distribution[doc_types[i]] += 1

            doc_treatments = [t.strip() for t in entities.treatment_plans]
            self.report.treatment_per_doc.append(doc_treatments)

        # 用 numpy 批量计算每个检查指标的描述性统计
        for name, data in self.report.indicator_stats.items():
            vals = data.get("raw_values", [])
            if vals:
                arr = np.array(vals)
                self.report.indicator_stats[name] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "count": len(vals),
                }
            else:
                self.report.indicator_stats[name] = {
                    "mean": 0, "std": 0, "min": 0, "max": 0, "count": 0,
                }

        logger.info(
            f"Trend analysis complete: {self.report.total_documents} docs, "
            f"{len(self.report.disease_frequency)} unique diseases, "
            f"{len(self.report.symptom_frequency)} unique symptoms"
        )
        return self.report

    def create_disease_pie_chart(self, top_n: int = 10) -> plt.Figure:
        """生成高频疾病饼图——回答"这批病历中什么病最多？"

        使用 Set3 柔和调色盘，startangle=90 使饼图从 12 点钟方向开始，
        百分比标签精确到 1 位小数。
        """
        top = self.report.disease_frequency.most_common(top_n)
        if not top:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.text(0.5, 0.5, "无疾病数据", ha="center", va="center", fontsize=14)
            return fig

        labels, sizes = zip(*top)
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))

        fig, ax = plt.subplots(figsize=(8, 6))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, autopct="%1.1f%%",
            colors=colors, startangle=90,
            textprops={"fontsize": 10},
        )
        ax.set_title("高频疾病分布", fontsize=14, fontweight="bold", pad=16)
        fig.tight_layout()
        return fig

    def create_symptom_bar_chart(self, top_n: int = 15) -> plt.Figure:
        """生成高频症状水平柱状图——回答"患者最常报告什么症状？"

        水平柱状图适合中文标签长度不一的特点，青色 (#0891B2) 与医疗主题配色一致。
        数据倒序排列使最高频项显示在图顶部，每根柱子右侧标注具体数值。
        """
        top = self.report.symptom_frequency.most_common(top_n)
        if not top:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, "无症状数据", ha="center", va="center", fontsize=14)
            return fig

        labels, values = zip(*top)
        labels = list(reversed(labels))
        values = list(reversed(values))

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(labels, values, color="#0891B2", height=0.6)
        ax.set_xlabel("出现次数", fontsize=11)
        ax.set_title("高频症状统计", fontsize=14, fontweight="bold")
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=10)
        fig.tight_layout()
        return fig

    def create_medication_bar_chart(self, top_n: int = 15) -> plt.Figure:
        """生成高频用药水平柱状图——回答"什么药开得最多？"

        绿色 (#059669) 与医疗/健康主题一致，与症状图的青色形成视觉区分。
        """
        top = self.report.medication_frequency.most_common(top_n)
        if not top:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, "无用药数据", ha="center", va="center", fontsize=14)
            return fig

        labels, values = zip(*top)
        labels = list(reversed(labels))
        values = list(reversed(values))

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(labels, values, color="#059669", height=0.6)
        ax.set_xlabel("处方次数", fontsize=11)
        ax.set_title("高频用药统计", fontsize=14, fontweight="bold")
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=10)
        fig.tight_layout()
        return fig

    def create_treatment_bar_chart(self, top_n: int = 12) -> plt.Figure:
        """生成治疗方案分布水平柱状图——回答"常用治疗策略有哪些？"

        紫色 (#7C3AED) 区分于其他图表，top_n 默认 12 因为治疗方案种类通常较少。
        """
        top = self.report.treatment_frequency.most_common(top_n)
        if not top:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, "无治疗方案数据", ha="center", va="center", fontsize=14)
            return fig

        labels, values = zip(*top)
        labels = list(reversed(labels))
        values = list(reversed(values))

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(labels, values, color="#7C3AED", height=0.5)
        ax.set_xlabel("出现次数", fontsize=11)
        ax.set_title("治疗方案分布", fontsize=14, fontweight="bold")
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=10)
        fig.tight_layout()
        return fig

    def create_treatment_trend_chart(self, top_n: int = 8) -> plt.Figure:
        """生成治疗方案累计趋势折线图——回答"随着文档增多，各方案的累计频次如何收敛？"

        每篇文档扫描后累加计数，形成阶梯上升曲线。如果某条线趋于平缓说明该方案
        已不再出现在后续文档中；持续上升说明是通用高频方案。
        图例放在图外右侧避免遮挡数据线，markevery 减少密集标记点。
        """
        if not self.report.treatment_per_doc:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.text(0.5, 0.5, "无治疗方案数据", ha="center", va="center", fontsize=14)
            return fig

        # 取全局 top-N 治疗方案
        top_treatments = [t for t, _ in self.report.treatment_frequency.most_common(top_n)]

        # 计算逐文档的累计出现次数
        cum_counts = {t: [] for t in top_treatments}
        doc_indices = list(range(1, len(self.report.treatment_per_doc) + 1))

        running = {t: 0 for t in top_treatments}
        for doc_treats in self.report.treatment_per_doc:
            for t in top_treatments:
                if t in doc_treats:
                    running[t] += 1
                cum_counts[t].append(running[t])

        fig, ax = plt.subplots(figsize=(11, 5))
        colors = plt.cm.tab10(np.linspace(0, 1, len(top_treatments)))

        for i, t in enumerate(top_treatments):
            ax.plot(doc_indices, cum_counts[t], color=colors[i], linewidth=2,
                    marker='o', markersize=3, label=t,
                    markevery=max(1, len(doc_indices) // 10))  # 每隔约 10% 打一个标记点

        ax.set_xlabel("文档序号", fontsize=11)
        ax.set_ylabel("累计出现次数", fontsize=11)
        ax.set_title("治疗方案累计趋势", fontsize=14, fontweight="bold")
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9,
                  title="治疗方案", title_fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_xlim(1, len(doc_indices))
        fig.tight_layout()
        return fig

    def create_indicator_heatmap(self) -> plt.Figure:
        """生成检查指标分布图——回答"哪些检查指标最常被提及？"

        注意：本质是水平柱状图而非真正的热力图（heatmap），方法名有歧义。
        颜色判断逻辑 (m > 0 则红色) 是占位实现——几乎所有医学检验指标均值 > 0，
        实际应基于正常参考范围 (normal_range) 判断异常率。
        柱高随指标数量动态调整，避免标签重叠。
        """
        stats = self.report.indicator_stats
        if not stats:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, "无检查指标数据", ha="center", va="center", fontsize=14)
            return fig

        names = list(stats.keys())
        means = [stats[n]["mean"] for n in names]
        counts = [stats[n]["count"] for n in names]

        # 柱高按指标数量动态计算
        fig, ax = plt.subplots(figsize=(10, max(3, len(names) * 0.4)))
        colors = ["#DC2626" if m > 0 else "#0891B2" for m in means]
        bars = ax.barh(names, counts, color=colors, height=0.5)
        ax.set_xlabel("出现次数", fontsize=11)
        ax.set_title("检查指标分布（红色=均值偏高）", fontsize=14, fontweight="bold")
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    str(cnt), va="center", fontsize=10)
        fig.tight_layout()
        return fig

    def generate_summary_html(self) -> str:
        """生成趋势分析 HTML 摘要卡片。

        使用 2×2 CSS Grid 布局展示 Top 5 疾病/症状/药物/治疗，
        底部统计行显示文档总数、诊断覆盖率和唯一实体数量。
        所有样式内联，不依赖外部 CSS，可直接嵌入 Gradio HTML 组件。
        """
        r = self.report
        top_diseases = r.disease_frequency.most_common(5)
        top_symptoms = r.symptom_frequency.most_common(5)
        top_meds = r.medication_frequency.most_common(5)
        top_treatments = r.treatment_frequency.most_common(5)

        def _format_top(items):
            if not items:
                return "<em>无数据</em>"
            return ", ".join(
                f"<strong>{name}</strong>({cnt}次)"
                for name, cnt in items
            )

        return f"""
        <div style="padding:8px 0">
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
                <div style="background:var(--color-surface, #F8FAFC);padding:12px;border-radius:8px">
                    <div style="font-weight:600;margin-bottom:4px">高频疾病 (Top 5)</div>
                    <div style="font-size:13px">{_format_top(top_diseases)}</div>
                </div>
                <div style="background:var(--color-surface, #F8FAFC);padding:12px;border-radius:8px">
                    <div style="font-weight:600;margin-bottom:4px">高频症状 (Top 5)</div>
                    <div style="font-size:13px">{_format_top(top_symptoms)}</div>
                </div>
                <div style="background:var(--color-surface, #F8FAFC);padding:12px;border-radius:8px">
                    <div style="font-weight:600;margin-bottom:4px">常用药物 (Top 5)</div>
                    <div style="font-size:13px">{_format_top(top_meds)}</div>
                </div>
                <div style="background:var(--color-surface, #F8FAFC);padding:12px;border-radius:8px">
                    <div style="font-weight:600;margin-bottom:4px">常见治疗 (Top 5)</div>
                    <div style="font-size:13px">{_format_top(top_treatments)}</div>
                </div>
            </div>
            <p style="color:var(--color-text-sub);font-size:12px;margin-top:8px">
                分析文档数: {r.total_documents} | 有诊断文档: {r.documents_with_diagnosis} |
                独特疾病: {len(r.disease_frequency)} | 独特症状: {len(r.symptom_frequency)} |
                独特用药: {len(r.medication_frequency)}
            </p>
        </div>
        """
