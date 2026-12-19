"""Design tokens and Gradio theme configuration for the Medical Text Analysis System.

Design system: Accessible & Ethical (medical/healthcare)
Source: ui-ux-pro-max skill recommendation
"""

import gradio as gr


# ============================================================
# Design Tokens
# ============================================================

class Colors:
    """Semantic color tokens — cyan/teal medical palette."""
    # Primary
    primary = "#0891B2"
    primary_dark = "#0E7490"
    primary_light = "#22D3EE"
    primary_surface = "#ECFEFF"
    primary_border = "#A5F3FC"

    # Accent (health green)
    accent = "#059669"
    accent_light = "#10B981"
    accent_surface = "#ECFDF5"
    accent_border = "#6EE7B7"

    # Neutrals
    bg = "#F8FAFB"
    surface = "#FFFFFF"
    muted = "#F1F5F9"
    border = "#E2E8F0"
    border_light = "#F1F5F9"

    # Text
    text_primary = "#0F172A"
    text_secondary = "#475569"
    text_muted = "#94A3B8"
    text_on_primary = "#FFFFFF"

    # Semantic
    error = "#DC2626"
    error_surface = "#FEF2F2"
    error_border = "#FECACA"
    warning = "#D97706"
    warning_surface = "#FFFBEB"
    success = "#059669"
    success_surface = "#ECFDF5"


class Spacing:
    """4px-base spacing scale."""
    xs = "4px"
    sm = "8px"
    md = "16px"
    lg = "24px"
    xl = "32px"
    xl2 = "48px"
    card_padding = "20px"


class Typography:
    """Font configuration."""
    heading = "Figtree, ui-sans-serif, system-ui, sans-serif"
    body = "Noto Sans, ui-sans-serif, system-ui, sans-serif"
    mono = "JetBrains Mono, ui-monospace, monospace"
    size_base = "16px"
    size_sm = "14px"
    size_xs = "12px"
    size_lg = "18px"
    size_xl = "24px"
    size_2xl = "32px"


class Shadows:
    """Elevation shadow tokens."""
    card = "0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04)"
    card_hover = "0 4px 12px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.04)"
    header = "0 4px 14px rgba(8,145,178,0.2)"
    button = "0 2px 8px rgba(8,145,178,0.25)"
    modal = "0 20px 60px rgba(0,0,0,0.15)"


# ============================================================
# Gradio Theme
# ============================================================

def create_theme() -> gr.themes.Soft:
    """Create customized Gradio theme with medical/healthcare palette."""
    return gr.themes.Soft(
        primary_hue="cyan",
        secondary_hue="emerald",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Figtree"),
        font_mono=["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
        radius_size="md",
        spacing_size="md",
    ).set(
        body_text_color=Colors.text_primary,
        body_text_color_dark="#F1F5F9",
        background_fill_primary=Colors.bg,
        background_fill_primary_dark="#0F172A",
        background_fill_secondary=Colors.surface,
        background_fill_secondary_dark="#1E293B",
        border_color_primary=Colors.border,
        border_color_primary_dark="#334155",
        button_primary_background_fill=f"linear-gradient(135deg, {Colors.primary}, {Colors.primary_dark})",
        button_primary_background_fill_hover=f"linear-gradient(135deg, {Colors.primary_dark}, #155E75)",
        button_primary_text_color=Colors.text_on_primary,
        button_secondary_background_fill=Colors.surface,
        button_secondary_background_fill_hover=Colors.muted,
        button_secondary_border_color=Colors.border,
        block_label_text_color=Colors.text_primary,
        input_background_fill=Colors.surface,
        input_border_color=Colors.border,
        stat_background_fill=Colors.primary_surface,
        checkbox_background_color_selected=Colors.primary,
    )


# ============================================================
# Custom CSS
# ============================================================

APP_CSS = f"""
/* ===== Import Fonts ===== */
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@300;400;500;600;700&family=Noto+Sans:wght@300;400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ===== CSS Custom Properties ===== */
:root {{
    --color-primary: {Colors.primary};
    --color-primary-dark: {Colors.primary_dark};
    --color-primary-light: {Colors.primary_light};
    --color-primary-surface: {Colors.primary_surface};
    --color-accent: {Colors.accent};
    --color-accent-light: {Colors.accent_light};
    --color-accent-surface: {Colors.accent_surface};
    --color-error: {Colors.error};
    --color-error-surface: {Colors.error_surface};
    --color-warning: {Colors.warning};
    --color-warning-surface: {Colors.warning_surface};
    --color-success: {Colors.success};
    --color-success-surface: {Colors.success_surface};
    --color-text: {Colors.text_primary};
    --color-text-secondary: {Colors.text_secondary};
    --color-text-muted: {Colors.text_muted};
    --color-surface: {Colors.surface};
    --color-bg: {Colors.bg};
    --color-border: {Colors.border};
    --font-heading: {Typography.heading};
    --font-body: {Typography.body};
    --font-mono: {Typography.mono};
    --space-xs: {Spacing.xs};
    --space-sm: {Spacing.sm};
    --space-md: {Spacing.md};
    --space-lg: {Spacing.lg};
    --space-xl: {Spacing.xl};
    --space-2xl: {Spacing.xl2};
    --card-shadow: {Shadows.card};
    --card-shadow-hover: {Shadows.card_hover};
    --radius-md: 8px;
    --radius-lg: 12px;
}}

/* ===== Global Reset ===== */
body {{
    font-family: var(--font-body);
    -webkit-font-smoothing: antialiased;
}}

h1, h2, h3, h4, h5, h6 {{
    font-family: var(--font-heading);
}}

/* ===== App Header ===== */
.app-header {{
    background: linear-gradient(135deg, {Colors.primary} 0%, {Colors.primary_dark} 100%);
    border-radius: var(--radius-lg);
    padding: 28px 36px;
    margin-bottom: 24px;
    color: white;
    text-align: center;
    box-shadow: {Shadows.header};
}}
.app-header h1 {{
    font-size: 30px;
    font-weight: 700;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
    font-family: var(--font-heading);
    color: white !important;
}}
.app-header h3 {{
    font-size: 15px;
    font-weight: 500;
    opacity: 0.92;
    margin: 0;
    color: white !important;
}}
.app-header p {{
    font-size: 13px;
    opacity: 0.88;
    margin: 8px 0 0 0;
    font-style: italic;
    color: white !important;
    font-weight: 400;
    line-height: 1.5;
    text-shadow: 0 1px 2px rgba(0,0,0,0.1);
}}
.header-status {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255,255,255,0.18);
    backdrop-filter: blur(4px);
    border-radius: 20px;
    padding: 6px 18px;
    font-size: 14px;
    margin-top: 10px;
    font-weight: 500;
}}

/* ===== Card System ===== */
.card {{
    background: var(--color-surface);
    border: 1px solid #CBD5E1;
    border-radius: var(--radius-lg);
    padding: var(--space-lg);
    margin-bottom: 18px;
    box-shadow: var(--card-shadow);
    transition: box-shadow 0.2s ease;
}}
.card:hover {{
    box-shadow: var(--card-shadow-hover);
}}
.card-header {{
    font-size: 15px;
    font-weight: 600;
    color: var(--color-primary-dark);
    background: #F0F9FA;
    border-bottom: 2px solid var(--color-primary-light);
    padding: 10px 16px;
    margin: 0 0 16px 0;
    border-radius: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: var(--font-heading);
}}
.card {{
    background: var(--color-surface);
    border: 1px solid #CBD5E1;
    border-radius: var(--radius-lg);
    padding: var(--space-lg);
    margin-bottom: 18px;
    box-shadow: var(--card-shadow);
    transition: box-shadow 0.2s ease;
}}
.card-header .icon {{
    font-size: 18px;
}}

/* ===== Metric Cards ===== */
.metric-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 20px;
}}
@media (max-width: 900px) {{
    .metric-grid {{
        grid-template-columns: repeat(2, 1fr);
    }}
}}
.metric-card {{
    background: var(--color-surface);
    border: 1px solid #CBD5E1;
    border-radius: var(--radius-lg);
    padding: 18px 16px;
    text-align: center;
    box-shadow: var(--card-shadow);
    transition: box-shadow 0.2s ease;
    min-height: 90px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}
.metric-card:hover {{
    box-shadow: var(--card-shadow-hover);
}}
.metric-card .metric-value {{
    font-size: 26px;
    font-weight: 700;
    color: var(--color-primary);
    font-family: var(--font-heading);
    line-height: 1.2;
    word-break: break-all;
}}
.metric-card .metric-unit {{
    font-size: 13px;
    font-weight: 400;
    color: var(--color-text-muted);
}}
.metric-card .metric-label {{
    font-size: 11px;
    color: var(--color-text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-top: 6px;
    font-weight: 600;
}}

/* ===== Entity Badges ===== */
.entity-badge {{
    display: inline-block;
    border-radius: 14px;
    padding: 3px 12px;
    font-size: 12px;
    font-weight: 500;
    margin: 2px 4px 2px 0;
    line-height: 1.6;
}}
.entity-badge.disease {{
    background: #FEF2F2;
    color: #DC2626;
    border: 1px solid #FECACA;
}}
.entity-badge.symptom {{
    background: #FFF7ED;
    color: #EA580C;
    border: 1px solid #FED7AA;
}}
.entity-badge.indicator {{
    background: var(--color-primary-surface);
    color: var(--color-primary-dark);
    border: 1px solid var(--color-primary-light);
}}
.entity-badge.treatment {{
    background: var(--color-accent-surface);
    color: var(--color-accent);
    border: 1px solid var(--color-accent-light);
}}
.entity-badge.medication {{
    background: #EDE9FE;
    color: #5B21B6;
    border: 1px solid #C4B5FD;
}}

/* ===== Buttons ===== */
button.primary, .primary-btn {{
    font-weight: 600 !important;
    letter-spacing: 0.2px !important;
    transition: all 0.2s ease !important;
}}
button.primary:hover {{
    box-shadow: {Shadows.button} !important;
    transform: translateY(-1px);
}}

/* ===== Tab Navigation ===== */
.tabs .tab-nav button {{
    font-weight: 500 !important;
    color: var(--color-text-secondary) !important;
    border-bottom: 3px solid transparent !important;
    transition: all 0.2s ease !important;
}}
.tabs .tab-nav button.selected {{
    color: var(--color-primary) !important;
    border-bottom-color: var(--color-primary) !important;
    font-weight: 600 !important;
}}

/* ===== Extraction Result Display ===== */
.extraction-result-wrapper {{
    padding: 4px 0;
}}
.result-main-title {{
    font-size: 20px;
    font-weight: 700;
    color: var(--color-primary-dark);
    margin: 0 0 18px 0;
    padding-bottom: 12px;
    border-bottom: 2px solid var(--color-primary-surface);
    font-family: var(--font-heading);
}}
.result-section {{
    margin-bottom: 18px;
}}
.result-section-title {{
    font-size: 14px;
    font-weight: 600;
    color: var(--color-text);
    margin: 0 0 8px 0;
    padding-left: 10px;
    border-left: 3px solid var(--color-primary);
    font-family: var(--font-heading);
}}
.badge-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding-left: 13px;
}}

/* ===== Extraction Stats Bar ===== */
.extraction-stats {{
    display: flex;
    gap: 4px;
    margin-bottom: 20px;
    padding: 12px 16px;
    background: #F8FAFC;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
}}
.stat-item {{
    flex: 1;
    text-align: center;
    padding: 4px 0;
    border-right: 1px solid #E2E8F0;
}}
.stat-item:last-child {{ border-right: none; }}
.stat-count {{
    display: block;
    font-size: 20px;
    font-weight: 700;
    color: var(--color-primary-dark);
    font-family: var(--font-heading);
    line-height: 1.3;
}}
.stat-label {{
    display: block;
    font-size: 11px;
    color: var(--color-text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-weight: 500;
}}

/* ===== Indicator Table ===== */
.indicator-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-left: 13px;
}}
.indicator-table thead th {{
    text-align: left;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 600;
    color: var(--color-text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
    border-bottom: 2px solid #E2E8F0;
    background: transparent;
}}
.indicator-table tbody td {{
    padding: 8px 12px;
    border-bottom: 1px solid #F1F5F9;
    vertical-align: middle;
}}
.ind-name {{
    font-weight: 600;
    color: var(--color-text);
    min-width: 120px;
}}
.ind-value {{
    font-weight: 700;
    color: var(--color-primary-dark);
    font-family: var(--font-mono);
    font-size: 13px;
}}
.ind-ref {{
    color: var(--color-text-muted);
    font-size: 12px;
}}

/* ===== Medication Cards ===== */
.med-list {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-left: 13px;
}}
.med-card {{
    background: #FAFBFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 12px 16px;
    transition: border-color 0.15s;
}}
.med-card:hover {{
    border-color: #C4B5FD;
}}
.med-name {{
    font-size: 14px;
    font-weight: 700;
    color: #5B21B6;
    margin-bottom: 6px;
    font-family: var(--font-heading);
}}
.med-details {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 18px;
}}
.med-field {{
    font-size: 12px;
    color: var(--color-text-secondary);
}}
.med-field em {{
    font-style: normal;
    font-weight: 500;
    color: var(--color-text-muted);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.3px;
    margin-right: 2px;
}}

/* ===== Strategy Badge ===== */
.strategy-badge {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 18px;
    padding: 8px 16px;
    background: linear-gradient(135deg, #F0F9FA 0%, #ECFDF5 100%);
    border: 1px solid #A5F3FC;
    border-radius: 8px;
}}
.strategy-name {{
    font-size: 14px;
    font-weight: 700;
    color: var(--color-primary-dark);
    background: var(--color-primary-surface);
    padding: 4px 12px;
    border-radius: 4px;
    font-family: var(--font-heading);
}}
.strategy-desc {{
    font-size: 13px;
    color: var(--color-text-secondary);
    font-style: italic;
}}

/* ===== Reasoning Block (CoT / Role-Play) ===== */
.reasoning-block {{
    margin-bottom: 18px;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    overflow: hidden;
}}
.reasoning-header {{
    background: #F8FAFC;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
    color: var(--color-text-secondary);
    border-bottom: 1px solid #E2E8F0;
    font-family: var(--font-heading);
}}
.reasoning-content {{
    padding: 12px 16px;
    font-size: 13px;
    line-height: 1.8;
    color: var(--color-text);
    max-height: 300px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
}}
.no-result {{
    color: #94A3B8;
    font-style: italic;
    font-size: 13px;
    padding-left: 13px;
}}

/* ===== Chatbot Styling ===== */
.chatbot .message.user {{
    background: var(--color-primary-surface) !important;
    border-radius: 14px 14px 4px 14px !important;
    border: 1px solid var(--color-primary-light) !important;
}}
.chatbot .message.bot {{
    background: var(--color-surface) !important;
    border-radius: 14px 14px 14px 4px !important;
    border: 1px solid var(--color-border) !important;
}}

/* ===== Dataframe Styling ===== */
.dataframe-wrapper table {{
    border-collapse: separate !important;
    border-spacing: 0 !important;
}}
.dataframe-wrapper thead th {{
    background: #F8FAFC !important;
    font-weight: 600 !important;
    color: var(--color-text) !important;
    border-bottom: 2px solid var(--color-border) !important;
    padding: 10px 14px !important;
    font-size: 13px !important;
}}
.dataframe-wrapper tbody tr:nth-child(even) {{
    background: #FAFBFC !important;
}}
.dataframe-wrapper tbody tr:hover {{
    background: var(--color-primary-surface) !important;
}}

/* ===== Status Dots ===== */
.status-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
    flex-shrink: 0;
}}
.status-dot.online {{
    background: #22C55E;
    box-shadow: 0 0 6px rgba(34,197,94,0.5);
}}
.status-dot.offline {{
    background: #CBD5E1;
}}
.status-dot.warning {{
    background: var(--color-warning);
    box-shadow: 0 0 6px rgba(217,119,6,0.4);
}}

/* ===== Status Bar ===== */
.context-status-bar {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 12px 16px;
    border-radius: var(--radius-md);
    font-size: 14px;
    font-weight: 500;
    margin-bottom: 12px;
}}
.context-status-bar.ready {{
    background: var(--color-accent-surface);
    color: #065F46;
    border: 1px solid var(--color-accent-light);
    font-weight: 600;
}}
.context-status-bar.empty {{
    background: var(--color-warning-surface);
    color: #92400E;
    border: 1px solid #FDE68A;
    font-weight: 600;
}}

/* ===== Smart Q&A Context Panel ===== */
.ctx-status-bar {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 16px;
    background: var(--color-accent-surface);
    color: #065F46;
    border: 1px solid var(--color-accent-light);
}}
.ctx-main-title {{
    font-size: 16px;
    font-weight: 700;
    color: var(--color-primary-dark);
    margin: 0 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid var(--color-primary-surface);
    font-family: var(--font-heading);
}}
.ctx-content {{
    padding: 0;
}}
.ctx-section {{
    margin-bottom: 14px;
}}
.ctx-section-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--color-text);
    margin: 0 0 6px 0;
    padding-left: 8px;
    border-left: 3px solid var(--color-primary);
    font-family: var(--font-heading);
}}

/* ===== Error Display ===== */
.error-card {{
    background: var(--color-error-surface);
    border: 1px solid var(--color-error);
    border-radius: var(--radius-md);
    padding: 16px 20px;
    margin: 12px 0;
}}
.error-card h4 {{
    color: var(--color-error);
    margin: 0 0 6px 0;
    font-family: var(--font-heading);
}}
.error-card p {{
    margin: 0;
    color: var(--color-text);
    font-size: 14px;
}}
.error-card .suggestion {{
    margin-top: 8px;
    font-size: 13px;
    color: var(--color-text-secondary);
}}

/* ===== Loading Overlay ===== */
.loading-overlay {{
    display: none;
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(15,23,42,0.3);
    z-index: 9999;
    justify-content: center;
    align-items: center;
    backdrop-filter: blur(2px);
}}
.loading-overlay.visible {{
    display: flex;
}}
.loading-content {{
    background: white;
    border-radius: var(--radius-lg);
    padding: 32px 40px;
    text-align: center;
    box-shadow: var(--card-shadow-hover);
}}
.spinner {{
    width: 36px;
    height: 36px;
    border: 3px solid var(--color-border);
    border-top: 3px solid var(--color-primary);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 14px;
}}
.loading-content p {{
    color: var(--color-text-secondary);
    font-size: 14px;
    margin: 0;
}}
@keyframes spin {{
    to {{ transform: rotate(360deg); }}
}}

/* ===== Progress Steps ===== */
.progress-steps {{
    display: flex;
    gap: 8px;
    justify-content: center;
    margin: 16px 0;
}}
.progress-step {{
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 600;
    border: 2px solid var(--color-border);
    color: var(--color-text-muted);
    background: white;
}}
.progress-step.completed {{
    background: var(--color-accent);
    border-color: var(--color-accent);
    color: white;
}}
.progress-step.active {{
    border-color: var(--color-primary);
    color: var(--color-primary);
    background: var(--color-primary-surface);
}}
.progress-label {{
    text-align: center;
    font-size: 13px;
    color: var(--color-text-secondary);
    margin-bottom: 12px;
}}

/* ===== Animations ===== */
@keyframes fadeIn {{
    from {{ opacity: 0; transform: translateY(4px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
.tabitem_panel {{
    animation: fadeIn 0.2s ease-out;
}}
@keyframes successPulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(5,150,105,0.4); }}
    70% {{ box-shadow: 0 0 0 10px rgba(5,150,105,0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(5,150,105,0); }}
}}
.extraction-success {{
    animation: successPulse 1.5s ease-out;
}}

/* ===== Custom Scrollbar ===== */
::-webkit-scrollbar {{
    width: 6px;
    height: 6px;
}}
::-webkit-scrollbar-track {{
    background: transparent;
}}
::-webkit-scrollbar-thumb {{
    background: #CBD5E1;
    border-radius: 3px;
}}
::-webkit-scrollbar-thumb:hover {{
    background: #94A3B8;
}}

/* ===== Accessibility ===== */
*:focus-visible {{
    outline: 2px solid var(--color-primary) !important;
    outline-offset: 2px !important;
}}

/* ===== Examples as Clickable Items ===== */
.gr-examples .example {{
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
    padding: 6px 14px !important;
    font-size: 13px !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
}}
.gr-examples .example:hover {{
    background: var(--color-primary-surface) !important;
    border-color: var(--color-primary-light) !important;
    color: var(--color-primary-dark) !important;
}}

/* ===== Config Table ===== */
.config-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
}}
.config-table td {{
    padding: 8px 14px;
    border-bottom: 1px solid #F1F5F9;
}}
.config-table td:first-child {{
    font-weight: 600;
    color: var(--color-text-secondary);
    width: 200px;
    white-space: nowrap;
}}
.config-table td:last-child {{
    color: var(--color-text);
    font-family: var(--font-mono);
    font-size: 13px;
}}
.app-footer {{
    text-align: center;
    padding: 20px;
    color: var(--color-text-muted);
    font-size: 12px;
    border-top: 1px solid var(--color-border);
    margin-top: 32px;
}}

/* ===== Upload Area ===== */
.upload-hint {{
    text-align: center;
    padding: 24px;
    border: 2px dashed var(--color-border);
    border-radius: var(--radius-lg);
    color: var(--color-text-muted);
    font-size: 14px;
    background: #FAFBFC;
    margin-bottom: 12px;
    transition: border-color 0.2s ease;
}}
.upload-hint:hover {{
    border-color: var(--color-primary-light);
}}

/* ===== Responsive Adjustments ===== */
@media (max-width: 768px) {{
    .app-header {{
        padding: 20px;
    }}
    .app-header h1 {{
        font-size: 22px;
    }}
    .metric-grid {{
        grid-template-columns: repeat(2, 1fr);
    }}
}}
"""
