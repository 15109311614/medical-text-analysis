"""Reusable UI component builders for the Medical Text Analysis System.

All builders return either Gradio components or HTML strings
to be consumed by gr.HTML / gr.Markdown in app.py.
"""

import gradio as gr

from frontend.theme import Colors


# ============================================================
# Header & Footer
# ============================================================

def build_header_html() -> str:
    """Professional medical header with system name and status indicator."""
    return f"""
    <div class="app-header">
        <h1>医疗文本智能分析与问答系统</h1>
        <h3>DeepSeek-R1-Distill-Qwen-7B &middot; OpenAI 兼容 API</h3>
        <p>电子病历摘要、出院小结、检验报告描述 &mdash; 结构化信息抽取与智能问答</p>
        <div class="header-status">
            <span class="status-dot online"></span> 系统就绪
        </div>
    </div>
    """


def build_footer_html() -> str:
    """App footer."""
    return '<div class="app-footer">医疗文本智能分析系统 &mdash; 基于 DeepSeek-R1-Distill-Qwen-7B</div>'


# ============================================================
# Cards
# ============================================================

def build_card_header_html(title: str, icon: str = "") -> str:
    """HTML for a card header with optional icon."""
    icon_part = f'<span class="icon">{icon}</span>' if icon else ""
    return f'<div class="card-header">{icon_part} {title}</div>'


def build_upload_hint_html() -> str:
    """Upload area visual hint."""
    return '<div class="upload-hint">拖拽文件到此处或点击浏览 &mdash; 支持 TXT、Markdown、CSV 格式</div>'


# ============================================================
# Entity Badges
# ============================================================

BADGE_TYPE_MAP = {
    "disease": "disease",
    "symptom": "symptom",
    "indicator": "indicator",
    "treatment": "treatment",
    "medication": "medication",
}


def build_entity_badge_html(text: str, badge_type: str = "indicator") -> str:
    """HTML span for a single colored entity badge."""
    css_class = BADGE_TYPE_MAP.get(badge_type, "indicator")
    return f'<span class="entity-badge {css_class}">{text}</span>'


def build_entity_badges_html(items: list, badge_type: str) -> str:
    """HTML string of entity badges for a list of items."""
    if not items:
        return '<span style="color: #94A3B8; font-style: italic;">未检出</span>'
    return " ".join(build_entity_badge_html(str(item), badge_type) for item in items)


# ============================================================
# Metric Cards (System Status)
# ============================================================

def build_metric_card_html(label: str, value: str, unit: str = "", trend: str = "") -> str:
    """HTML for a single metric card used on the System Monitor tab."""
    unit_span = f'<span class="metric-unit"> {unit}</span>' if unit else ""
    return f"""
    <div class="metric-card">
        <div class="metric-value">{value}{unit_span}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


# ============================================================
# Status Indicators
# ============================================================

def build_status_dot_html(online: bool) -> str:
    """HTML for a colored status dot."""
    css_class = "online" if online else "offline"
    return f'<span class="status-dot {css_class}"></span>'


def build_context_status_bar_html(has_context: bool, summary: str = "") -> str:
    """Show whether medical context is loaded for Q&A."""
    if has_context:
        short = summary[:120] + "..." if len(summary) > 120 else summary
        return f"""
        <div class="context-status-bar ready">
            <span class="status-dot online"></span>
            上下文已加载 &mdash; {short}
        </div>
        """
    else:
        return f"""
        <div class="context-status-bar empty">
            <span class="status-dot warning"></span>
            尚未加载医疗上下文，请先在<strong>信息抽取</strong>标签页中完成分析。
        </div>
        """


# ============================================================
# Extraction Result Summary
# ============================================================

def build_extraction_summary_html(entities, strategy_name: str = "", strategy_desc: str = "", reasoning_text: str = "") -> str:
    """Build a polished extraction results display with stats bar, indicator table, and medication cards."""

    # --- Strategy badge ---
    strategy_labels = {
        "zero-shot": ("零样本直接抽取", "直接输出结构化 JSON，快速简洁"),
        "few-shot": ("少样本示例学习", "参考 2 个标注示例模仿抽取逻辑"),
        "chain-of-thought": ("思维链逐步推理", "分步分析：疾病→症状→指标→治疗→用药"),
        "role-play": ("角色扮演", "模拟主任医师审核病历进行专业抽取"),
    }
    l, d = strategy_labels.get(strategy_name, (strategy_name, strategy_desc))
    strategy_html = f'<div class="strategy-badge"><span class="strategy-name">{l}</span><span class="strategy-desc">{d}</span></div>'

    # --- Reasoning block ---
    reasoning_html = ""
    if reasoning_text:
        hdr_map = {"chain-of-thought": "推理过程", "role-play": "审核意见",
                   "zero-shot": "分析过程", "few-shot": "分析过程"}
        hdr = hdr_map.get(strategy_name, "分析过程")
        reasoning_html = f'<div class="reasoning-block"><div class="reasoning-header">{hdr}</div><div class="reasoning-content">{reasoning_text.replace(chr(10), "<br>")}</div></div>'

    # --- Stats bar ---
    stats = (
        ("疾病", len(entities.disease_names)),
        ("症状", len(entities.symptoms)),
        ("指标", len(entities.test_indicators)),
        ("治疗", len(entities.treatment_plans)),
        ("用药", len(entities.medication_info)),
    )
    items = "".join(f'<div class="stat-item"><span class="stat-count">{c}</span><span class="stat-label">{l}</span></div>' for l, c in stats)
    stats_html = f'<div class="extraction-stats">{items}</div>'

    # --- Diseases, Symptoms, Treatments (badge rows) ---
    disease = build_entity_badges_html(entities.disease_names, "disease")
    symptoms = build_entity_badges_html(entities.symptoms, "symptom")
    treatments = build_entity_badges_html(entities.treatment_plans, "treatment")

    # --- Indicators as table ---
    if entities.test_indicators:
        rows = []
        for ti in entities.test_indicators:
            v = (ti.value or "").strip()
            u = (ti.unit or "").strip()
            if u and v.endswith(u):
                dv = v
            elif v and u:
                dv = f"{v} {u}"
            else:
                dv = v or "—"
            ref = ti.normal_range or "—"
            rows.append(f'<tr><td class="ind-name">{ti.name}</td><td class="ind-value">{dv}</td><td class="ind-ref">{ref}</td></tr>')
        indicators_html = f'<table class="indicator-table"><thead><tr><th>指标名称</th><th>检测值</th><th>参考范围</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
    else:
        indicators_html = '<div class="no-result">未检出</div>'

    # --- Medications as cards (with frequency translation) ---
    _freq_map = {
        "qd": "每日1次", "bid": "每日2次", "tid": "每日3次", "qid": "每日4次",
        "qod": "隔日1次", "qw": "每周1次", "biw": "每周2次", "tiw": "每周3次",
        "prn": "按需服用", "hs": "睡前", "ac": "饭前", "pc": "饭后",
        "qam": "每晨", "qpm": "每晚", "q4h": "每4小时", "q6h": "每6小时",
        "q8h": "每8小时", "q12h": "每12小时", "stat": "立即",
        "qm": "每晨", "qn": "每晚", "qbh": "每2小时",
    }
    def _tr_freq(s):
        s = s.strip().lower().rstrip('.')
        return _freq_map.get(s, s)
    if entities.medication_info:
        cards = []
        for med in entities.medication_info:
            fields = []
            if med.dosage: fields.append(f'<span class="med-field"><em>剂量</em> {med.dosage}</span>')
            if med.frequency: fields.append(f'<span class="med-field"><em>频次</em> {_tr_freq(med.frequency)}</span>')
            if med.route: fields.append(f'<span class="med-field"><em>途径</em> {med.route}</span>')
            if med.duration: fields.append(f'<span class="med-field"><em>疗程</em> {med.duration}</span>')
            cards.append(f'<div class="med-card"><div class="med-name">{med.name}</div><div class="med-details">{" ".join(fields)}</div></div>')
        meds_html = f'<div class="med-list">{"".join(cards)}</div>'
    else:
        meds_html = '<div class="no-result">未检出</div>'

    # --- Section helper ---
    def sec(title, content):
        return f'<div class="result-section"><h3 class="result-section-title">{title}</h3>{content}</div>'

    return f"""
    <div class="extraction-result-wrapper">
        {strategy_html}
        {reasoning_html}
        {stats_html}
        <div class="result-sections">
            {sec("疾病名称", f'<div class="badge-row">{disease}</div>')}
            {sec("临床症状", f'<div class="badge-row">{symptoms}</div>')}
            {sec("检查指标", indicators_html)}
            {sec("治疗方案", f'<div class="badge-row">{treatments}</div>')}
            {sec("用药信息", meds_html)}
        </div>
    </div>
    """


# ============================================================
# Error & Feedback
# ============================================================

def format_error_html(title: str, message: str, suggestion: str = "") -> str:
    """Structured error display with optional recovery suggestion."""
    suggestion_html = f'<p class="suggestion">建议: {suggestion}</p>' if suggestion else ""
    return f"""
    <div class="error-card">
        <h4>{title}</h4>
        <p>{message}</p>
        {suggestion_html}
    </div>
    """


# ============================================================
# Loading & Progress
# ============================================================

def build_loading_overlay_html() -> str:
    """Global loading overlay (hidden by default)."""
    return """
    <div id="global-loading" class="loading-overlay">
        <div class="loading-content">
            <div class="spinner"></div>
            <p id="loading-message">正在处理医疗文本...</p>
        </div>
    </div>
    """


def build_progress_html(stage: str, current: int, total: int) -> str:
    """Step progress indicator HTML."""
    steps_html = ""
    for i in range(1, total + 1):
        if i < current:
            cls = "completed"
        elif i == current:
            cls = "active"
        else:
            cls = ""
        steps_html += f'<div class="progress-step {cls}">{i}</div>'
    return f"""
    <div class="progress-steps">{steps_html}</div>
    <div class="progress-label">{stage}</div>
    """


# ============================================================
# Q&A Context Display
# ============================================================

def build_context_display_html(entities) -> str:
    """Build formatted patient context display for the Q&A tab."""
    if entities is None:
        return build_context_status_bar_html(has_context=False)

    def section_html(title: str, content: str) -> str:
        return f"""
        <div class="ctx-section">
            <h3 class="ctx-section-title">{title}</h3>
            <div class="badge-row">{content}</div>
        </div>
        """

    sections = []
    if entities.disease_names:
        sections.append(section_html("疾病", build_entity_badges_html(entities.disease_names, "disease")))
    if entities.symptoms:
        sections.append(section_html("症状", build_entity_badges_html(entities.symptoms, "symptom")))
    if entities.test_indicators:
        ti_parts = []
        for ti in entities.test_indicators:
            val = f"{ti.value} {ti.unit}".strip() if ti.value else "N/A"
            ti_parts.append(f"{ti.name}: {val}")
        sections.append(section_html("检查结果", build_entity_badges_html(ti_parts, "indicator")))
    if entities.treatment_plans:
        sections.append(section_html("治疗方案", build_entity_badges_html(entities.treatment_plans, "treatment")))
    if entities.medication_info:
        med_parts = []
        for m in entities.medication_info:
            detail = f"{m.dosage or ''} {m.frequency or ''}".strip()
            med_parts.append(f"{m.name} ({detail})" if detail else m.name)
        sections.append(section_html("用药", build_entity_badges_html(med_parts, "medication")))

    body = "\n".join(sections)

    return f"""
    <div class="ctx-status-bar">
        <span class="status-dot online"></span> 患者上下文已加载
    </div>

    <h3 class="ctx-main-title">当前患者分析</h3>

    <div class="ctx-content">
        {body}
    </div>
    """


# ============================================================
# JavaScript Helpers
# ============================================================

# ============================================================
# RAG Source Attribution
# ============================================================

def build_rag_source_html(documents: list, scores: list = None) -> str:
    """Build Markdown text for displaying knowledge base sources in Chatbot."""
    if not documents:
        return "\n\n---\n*（无知识库参考来源）*"

    lines = ["\n\n---\n**参考来源（知识库检索）**："]
    for i, doc in enumerate(documents):
        src_id = doc.get("id", f"src_{i}")
        title = doc.get("title", "未知来源")
        score = scores[i] if scores else None
        sc = f" (相似度 {score:.2f})" if score is not None else ""
        lines.append(f"- [{src_id}] {title}{sc}")

    return "\n".join(lines)


def build_rag_result_html(documents: list, scores: list, max_content_len: int = 600) -> str:
    """Build detailed results with document content, expandable per item.

    Args:
        documents: List of doc dicts with id, title, content, doc_type fields.
        scores: List of float similarity scores.
        max_content_len: Truncate content display to this many characters.
    """
    if not documents:
        return '<div style="color:#94A3B8;font-style:italic;padding:20px 0">未找到相关内容，请尝试更换查询词。</div>'

    items = []
    for i, doc in enumerate(documents):
        src_id = doc.get("id", f"src_{i}")
        title = doc.get("title", "未知来源")
        content = doc.get("content", "")
        score = scores[i] if i < len(scores) else 0

        # Truncate for display
        display_content = content[:max_content_len]
        if len(content) > max_content_len:
            display_content += f"...（共{len(content)}字）"

        # Score color
        if score >= 0.3:
            sc_color = "#059669"
        elif score >= 0.15:
            sc_color = "#D97706"
        else:
            sc_color = "#6B7280"

        sc_pct = f"{score * 100:.0f}%"

        items.append(f"""
        <div style="border:1px solid #E2E8F0;border-radius:8px;padding:12px;margin-bottom:10px;background:white">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
                <div>
                    <span style="background:#DBEAFE;color:#1E40AF;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600">[{src_id}]</span>
                    <span style="margin-left:8px;font-weight:600;font-size:14px">{title}</span>
                </div>
                <span style="font-size:13px;color:{sc_color};font-weight:600">{sc_pct}</span>
            </div>
            <div style="font-size:13px;color:#475569;line-height:1.6;background:#F8FAFC;padding:10px;border-radius:6px;max-height:200px;overflow-y:auto;white-space:pre-wrap">{display_content}</div>
        </div>
        """)

    return f"""
    <div style="margin-top:8px">
        <div style="font-weight:600;font-size:14px;margin-bottom:10px;color:var(--color-text)">
            🔍 检索结果（共 {len(documents)} 条，按相似度降序）
        </div>
        {''.join(items)}
    </div>
    """


def build_kb_status_html(status: dict) -> str:
    """Build knowledge base status display."""
    loaded = status.get("loaded", False)
    doc_count = status.get("document_count", 0)
    has_embeddings = status.get("has_embeddings", False)

    dot_class = "online" if loaded else "warning"
    if loaded:
        msg = f"知识库就绪 &mdash; {doc_count} 个文档已索引"
    else:
        msg = "知识库未加载，请运行 scripts/build_knowledge_base.py"

    emb_status = "嵌入模型已加载" if has_embeddings else "关键词模式（无嵌入模型）"

    return f"""
    <div class="kb-status" style="display:flex;align-items:center;gap:12px;padding:10px 16px;background:var(--color-surface);border-radius:8px;margin-bottom:12px">
        <span class="status-dot {dot_class}"></span>
        <span style="font-weight:500">{msg}</span>
        <span style="font-size:12px;color:var(--color-text-sub);margin-left:auto">{emb_status}</span>
    </div>
    """


# ============================================================
# Trend Analysis Display
# ============================================================

def build_trend_summary_html(report) -> str:
    """Build HTML summary for trend analysis results."""
    top_diseases = report.disease_frequency.most_common(3)
    top_symptoms = report.symptom_frequency.most_common(3)
    top_meds = report.medication_frequency.most_common(3)

    def _list(items):
        if not items:
            return "<em>无</em>"
        return ", ".join(f"<strong>{n}</strong>({c})" for n, c in items)

    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:16px">
        <div style="background:var(--color-accent-surface);padding:12px;border-radius:8px">
            <div style="font-size:12px;color:var(--color-text-sub)">分析文档数</div>
            <div style="font-size:28px;font-weight:700">{report.total_documents}</div>
        </div>
        <div style="background:#ECFDF5;padding:12px;border-radius:8px">
            <div style="font-size:12px;color:#065F46">有诊断文档</div>
            <div style="font-size:28px;font-weight:700;color:#059669">{report.documents_with_diagnosis}</div>
        </div>
        <div style="background:var(--color-surface);padding:12px;border-radius:8px">
            <div style="font-size:12px;color:var(--color-text-sub)">独特疾病</div>
            <div style="font-size:28px;font-weight:700">{len(report.disease_frequency)}</div>
        </div>
        <div style="background:var(--color-surface);padding:12px;border-radius:8px">
            <div style="font-size:12px;color:var(--color-text-sub)">独特症状</div>
            <div style="font-size:28px;font-weight:700">{len(report.symptom_frequency)}</div>
        </div>
    </div>
    <div style="font-size:13px;color:var(--color-text)">
        <div><strong>高频疾病:</strong> {_list(top_diseases)}</div>
        <div style="margin-top:4px"><strong>高频症状:</strong> {_list(top_symptoms)}</div>
        <div style="margin-top:4px"><strong>常用药物:</strong> {_list(top_meds)}</div>
    </div>
    """


def build_global_scripts_html() -> str:
    """Inject global JavaScript enhancements: keyboard shortcuts, char counter, loading overlay control."""
    return """
    <script>
    // === Keyboard Shortcuts ===
    document.addEventListener('keydown', function(e) {
        // Ctrl+Enter: click the first enabled primary button (usually Extract / Send)
        if (e.ctrlKey && e.key === 'Enter') {
            var btns = document.querySelectorAll('button.primary, button.variant-primary');
            for (var i = 0; i < btns.length; i++) {
                if (!btns[i].disabled) {
                    btns[i].click();
                    break;
                }
            }
        }
    });

    // === Character Counter for Textareas ===
    var observer = new MutationObserver(function() {
        document.querySelectorAll('textarea').forEach(function(ta) {
            if (!ta.dataset.counterAdded) {
                ta.dataset.counterAdded = '1';
                var counter = document.createElement('div');
                counter.style.cssText = 'text-align:right;font-size:11px;color:#94A3B8;margin-top:2px;';
                counter.className = 'char-count';
                ta.parentElement.appendChild(counter);
                var update = function() {
                    counter.textContent = ta.value.length + ' 个字符';
                };
                ta.addEventListener('input', update);
                update();
            }
        });
    });
    observer.observe(document.body, { childList: true, subtree: true });

    // === Auto-resize Chat Input ===
    document.addEventListener('input', function(e) {
        if (e.target.tagName === 'TEXTAREA') {
            e.target.style.height = 'auto';
            e.target.style.height = Math.min(e.target.scrollHeight, 200) + 'px';
        }
    });

    // === Copy JSON to Clipboard ===
    window.copyJSON = function(btn) {
        var codeBlock = btn.closest('.card').querySelector('code, pre');
        if (!codeBlock) {
            codeBlock = document.querySelector('pre code, .prose pre');
        }
        var text = codeBlock ? codeBlock.textContent : '';
        navigator.clipboard.writeText(text).then(function() {
            var orig = btn.textContent;
            btn.textContent = '已复制!';
            btn.style.color = '#059669';
            setTimeout(function() {
                btn.textContent = orig;
                btn.style.color = '';
            }, 1500);
        });
    };

    console.log('医疗文本智能分析系统 - UI 增强已加载');
    </script>
    """
