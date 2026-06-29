"""
============================================================
PRIVACY PIPELINE — Gradio UI  (app.py)
============================================================
Drop this file next to urdu_privacy_pipeline.py and run:

    pip install gradio
    python app.py

Then open http://localhost:7860
"""

import os
import re
import gradio as gr
from urdu_privacy_pipeline import PrivacyPreservingPipeline, get_logs
from config_manager import get_config, set_detection_mode, set_ollama_url, set_ollama_model
from timing_tracker import get_timing_summary
from model_loader import get_model_info, preload_all_models

# ── one shared pipeline instance ──────────────────────────────────────────────
_pipeline = None

def _update_config_from_ui(detection_mode: str, ollama_url: str, ollama_model: str) -> None:
    """Update configuration from UI without breaking pipeline"""
    set_detection_mode(detection_mode)
    if detection_mode == "ollama":
        set_ollama_url(ollama_url)
        set_ollama_model(ollama_model)

def _get_detection_flags_from_mode(detection_mode: str) -> tuple:
    """Convert detection mode to use_ollama and use_ollama_for_pii flags"""
    if detection_mode == "ollama":
        return True, True  # use_ollama=True, use_ollama_for_pii=True
    else:  # "nlp"
        return True, False  # use_ollama=True (for response), use_ollama_for_pii=False

def _get_config_html_display() -> str:
    """Get configuration display HTML"""
    config = get_config()
    detection_mode = config.detection_mode

    if detection_mode == "ollama":
        status_html = _get_ollama_config_html()
    else:
        status_html = _get_nlp_config_html()

    return status_html

def _get_ollama_config_html() -> str:
    """Get Ollama configuration display"""
    config = get_config()
    is_connected = config.ollama.is_connected()
    status_color = "#dcfce7" if is_connected else "#fee2e2"
    status_icon = "✅" if is_connected else "❌"
    status_text = "Connected" if is_connected else "Not Connected"

    html = f"""
    <div style="background: {status_color}; border-left: 4px solid {'#22c55e' if is_connected else '#ef4444'}; padding: 12px; border-radius: 4px; font-family: monospace; font-size: 12px;">
        <div><strong>🤖 Ollama Configuration:</strong></div>
        <div>🌐 URL: <code>{config.ollama.url}</code></div>
        <div>📦 Model: <code>{config.ollama.model}</code></div>
        <div>📊 Status: {status_icon} {status_text}</div>
    </div>
    """
    return html

def _get_nlp_config_html() -> str:
    """Get NLP configuration display"""
    models_info = get_model_info()
    html = f"""
    <div style="background: #dbeafe; border-left: 4px solid #3b82f6; padding: 12px; border-radius: 4px; font-family: monospace; font-size: 12px;">
        <div><strong>📚 NLP Configuration:</strong></div>
        <div>🇵🇰 Urdu Model: {models_info.get('urdu_nastaliq', '⚠️ Unknown')}</div>
        <div>🇬🇧 English Model: {models_info.get('spacy_english', '⚠️ Unknown')}</div>
        <div>🔐 Presidio: ✅ Active</div>
    </div>
    """
    return html

def _get_pipeline(use_ollama: bool = False, use_ollama_for_pii: bool = False) -> PrivacyPreservingPipeline:
    global _pipeline
    config = get_config()
    _pipeline = PrivacyPreservingPipeline(
        openai_api_key=None,
        use_real_openai=False,
        use_ollama=use_ollama,
        use_ollama_for_pii=use_ollama_for_pii,
        ollama_model=config.ollama.model,
        ollama_base_url=config.ollama.url,
    )
    return _pipeline


# ══════════════════════════════════════════════════════════════════════════════
# HTML RENDERERS
# ══════════════════════════════════════════════════════════════════════════════

def _hl(text: str) -> str:
    """Highlight placeholders like <PERSON_0001> inside pre blocks."""
    escaped = (text or "")
    escaped = escaped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(
        r"&lt;([A-Z_]+_\d{4})&gt;",
        r'<mark class="ph">&lt;\1&gt;</mark>',
        escaped,
    )


def _entity_rows(vault_slice: dict) -> str:
    if not vault_slice:
        return '<p class="dim">No entities detected.</p>'
    rows = ""
    for ph, info in vault_slice.items():
        # HTML-escape the placeholder so <PERSON_0001> isn't eaten by browser
        ph_escaped = ph.replace("<", "&lt;").replace(">", "&gt;")
        orig_escaped = str(info['original']).replace("<", "&lt;").replace(">", "&gt;")
        rows += f"""
        <tr>
          <td><code class="ph-code">{ph_escaped}</code></td>
          <td><code class="orig">{orig_escaped}</code></td>
          <td><span class="chip-type">{info['type']}</span></td>
        </tr>"""
    return f"""
    <table class="ent-table">
      <thead><tr>
        <th>Placeholder</th><th>Original value</th>
        <th>Type</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


def _text_box(label: str, content: str, accent: str = "#4f8ef7") -> str:
    return f"""
    <div class="tbox">
      <div class="tbox-label" style="color:{accent}">{label}</div>
      <pre class="tbox-pre">{_hl(content)}</pre>
    </div>"""


def _step_card(num: int, title: str, summary: str,
               body: str, color: str, icon: str) -> str:
    colors = {
        "blue":   ("#eff6ff", "#2563eb", "#dbeafe"),
        "teal":   ("#f0fdfa", "#0d9488", "#ccfbf1"),
        "amber":  ("#fffbeb", "#d97706", "#fde68a"),
        "purple": ("#faf5ff", "#7c3aed", "#ede9fe"),
        "green":  ("#f0fdf4", "#16a34a", "#dcfce7"),
        "red":    ("#fef2f2", "#dc2626", "#fecaca"),
    }
    bg, accent, badge_bg = colors.get(color, colors["blue"])
    return f"""
<div class="step-card" style="border-left-color:{accent};background:{bg}">
  <div class="step-header">
    <div class="step-badge" style="background:{badge_bg};color:{accent}">
      <span class="step-icon">{icon}</span>
      <span class="step-num">STEP {num}</span>
    </div>
    <div class="step-meta">
      <div class="step-title">{title}</div>
      <div class="step-summary" style="color:{accent}">{summary}</div>
    </div>
  </div>
  <div class="step-body">{body}</div>
</div>"""


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PROCESS FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def _apply_vault_to(original: str, vault_slice: dict) -> str:
    """Apply a subset of vault replacements to original text (right to left)."""
    result = original
    pairs = []
    for ph, info in vault_slice.items():
        idx = original.lower().find(info["original"].lower())
        if idx != -1:
            pairs.append((idx, ph, info["original"]))
    for _, ph, orig in sorted(pairs, key=lambda x: x[0], reverse=True):
        result = result.replace(orig, ph, 1)
    return result


def _check_ollama_status() -> tuple:
    """Check if Ollama is running and accessible"""
    import requests
    try:
        response = requests.get("http://localhost:11434", timeout=2)
        return True, "✅ Connected - Ollama running on localhost:11434"
    except Exception as e:
        return False, f"❌ Not connected - {str(e)}"

def _get_config_html() -> str:
    """Get configuration display HTML"""
    is_running, status = _check_ollama_status()

    html = f"""
    <div style="background: {'#dcfce7' if is_running else '#fee2e2'}; border-left: 4px solid {'#22c55e' if is_running else '#ef4444'}; padding: 12px; border-radius: 4px; font-family: monospace; font-size: 12px;">
        <div><strong>Ollama Configuration:</strong></div>
        <div>🌐 URL: <code>http://localhost:11434</code></div>
        <div>🤖 Model: <code>qwen2.5:1.5b</code></div>
        <div>📊 Status: {status}</div>
    </div>
    """
    return html

def _get_logs_display() -> str:
    """Get formatted logs for display in UI"""
    from urdu_privacy_pipeline import get_logs, get_request_logs

    logs = get_logs()
    if not logs or logs == "No logs available.":
        return "No logs yet. Run the pipeline to see logs here."

    # Show only last 20 log lines for readability
    log_lines = logs.split('\n')
    recent_logs = '\n'.join(log_lines[-20:])
    return recent_logs

def process(text: str, instruction: str, detection_mode: str, ollama_url: str, ollama_model: str, use_ollama_response: bool):
    """Process text with configuration-aware pipeline"""
    # Update configuration from UI
    _update_config_from_ui(detection_mode, ollama_url, ollama_model)

    # Convert detection mode to pipeline flags
    _, use_ollama_for_pii = _get_detection_flags_from_mode(detection_mode)
    use_ollama = use_ollama_response  # Response generation uses this flag

    if not text.strip():
        return _idle_html(), "", "", _idle_summary(), _get_logs_display(), _get_config_html_display()

    pipeline = _get_pipeline(use_ollama, use_ollama_for_pii)
    result   = pipeline.run(text.strip(), instruction.strip(), return_debug=True)
    dbg      = result["debug"]

    vault       = dbg["vault"]
    masked_text = dbg["masked_text"]
    llm_raw     = dbg["llm_raw_response"]
    final_text  = result["final_response"]
    logs        = dbg["logs"]
    request_id  = dbg.get("request_id", "N/A")
    duration_ms = dbg.get("request_duration_ms", 0)

    # ── Simplified 4-step pipeline ────────────────────────────────────────

    # STEP 1: Raw message received
    s1 = _step_card(
        1, "Raw customer message received",
        f"{len(text)} characters",
        _text_box("CUSTOMER MESSAGE", text, "#4f8ef7"),
        "blue", "📥",
    )

    # STEP 2: PII Detection & Masking
    s2 = _step_card(
        2, "PII Detection & Masking",
        f"{len(vault)} entities detected and masked",
        _entity_rows(vault) + f"""
        <div class="vault-stats">
          <div class="vs-item vs-total"><span class="vs-n">{len(vault)}</span><span class="vs-l">Entities Masked</span></div>
        </div>""",
        "purple", "🔍",
    )

    # STEP 3: Masked text sent to LLM
    s3 = _step_card(
        3, "Masked payload sent to LLM",
        "Zero real PII in payload · all values replaced with placeholders",
        _text_box("MASKED TEXT", masked_text, "#a78bfa"),
        "amber", "🛡️",
    )

    # STEP 4: Rehydrated response
    n_rehydrated = sum(1 for ph in vault if ph in llm_raw)
    s4 = _step_card(
        4, "Rehydrated response",
        f"{n_rehydrated}/{len(vault)} placeholders replaced locally · entirely on-prem",
        _text_box("FINAL PERSONALISED RESPONSE", final_text, "#34d399"),
        "green", "✅",
    )

    # Build simplified pipeline
    pipeline_html_out = f'<div class="pipeline-wrap">{"".join([s1, s2, s3, s4])}</div>'

    # Determine detection mode
    if use_ollama_for_pii:
        detection_mode = "🤖 Ollama PII"
    else:
        detection_mode = "Standard Gates"

    # Determine response mode
    if use_ollama:
        response_mode = "🏠 Ollama (local)"
    else:
        response_mode = "🎭 Mock (Demo)"

    # Build summary
    summary_html = f"""
    <div class="summary-panel">
      <div class="sum-row"><span class="sum-label">Request ID</span><span class="sum-val">{request_id}</span></div>
      <div class="sum-row"><span class="sum-label">Entities masked</span><span class="sum-val">{len(vault)}</span></div>
      <div class="sum-row"><span class="sum-label">Detection mode</span><span class="sum-val">{detection_mode}</span></div>
      <div class="sum-row"><span class="sum-label">Response mode</span><span class="sum-val">{response_mode}</span></div>
      <div class="sum-row"><span class="sum-label">Duration</span><span class="sum-val">{duration_ms:.0f}ms</span></div>
      <div class="sum-row"><span class="sum-label">Privacy status</span><span class="sum-val ok">✅ Protected</span></div>
    </div>"""

    return pipeline_html_out, masked_text, final_text, summary_html, _get_logs_display(), _get_config_html_display()


def _idle_html() -> str:
    return """
    <div class="idle-state">
      <div class="idle-icon">🔐</div>
      <div class="idle-title">Privacy Pipeline Ready</div>
      <div class="idle-sub">Enter a customer message and click <strong>Run Pipeline</strong></div>
    </div>"""

def _idle_summary() -> str:
    return '<div class="summary-panel"><p class="dim">Run pipeline to see summary.</p></div>'


# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════

CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

/* ── page background ── */
body, .gradio-container {
  background: #f4f6f9 !important;
  font-family: 'Inter', sans-serif !important;
  color: #1a202c !important;
}
.gradio-container { max-width: 1400px !important; margin: 0 auto !important; }

/* ── top bar ── */
.topbar {
  background: linear-gradient(90deg, #1e40af 0%, #2563eb 100%);
  border-bottom: none;
  padding: 16px 28px;
  display: flex;
  align-items: center;
  gap: 16px;
}
.topbar-icon { font-size: 26px; }
.topbar-title { font-size: 19px; font-weight: 700; color: #ffffff; letter-spacing: -0.2px; }
.topbar-subtitle { font-size: 12px; color: #bfdbfe; margin-top: 2px; }
.topbar-badges { margin-left: auto; display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
  background: rgba(255,255,255,0.18);
  border: 1px solid rgba(255,255,255,0.35);
  color: #ffffff;
  font-size: 11px; font-weight: 600;
  padding: 3px 11px; border-radius: 20px;
  font-family: 'JetBrains Mono', monospace;
}

/* ── gradio labels ── */
.gradio-container label {
  font-family: 'Inter', sans-serif !important;
  font-size: 11px !important; font-weight: 600 !important;
  color: #4b5563 !important; letter-spacing: 0.7px !important;
  text-transform: uppercase !important;
}

/* ── inputs ── */
textarea, input[type=text], input[type=password] {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 13px !important;
  background: #ffffff !important;
  border: 1px solid #d1d5db !important;
  border-radius: 8px !important;
  color: #111827 !important;
  padding: 10px 14px !important;
  transition: border-color 0.2s, box-shadow 0.2s !important;
}
textarea:focus, input:focus {
  border-color: #2563eb !important;
  box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
  outline: none !important;
}
.gr-checkbox label { text-transform: none !important; font-size: 13px !important; letter-spacing: 0 !important; color: #374151 !important; }

/* ── buttons ── */
button.primary {
  background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
  color: #fff !important; font-family: 'Inter', sans-serif !important;
  font-weight: 600 !important; font-size: 13px !important;
  border: none !important; border-radius: 8px !important; height: 44px !important;
  box-shadow: 0 2px 8px rgba(37,99,235,0.25) !important;
  transition: all 0.2s !important;
}
button.primary:hover { background: linear-gradient(135deg, #1e40af, #1d4ed8) !important; box-shadow: 0 4px 14px rgba(37,99,235,0.35) !important; }
button:not(.primary) {
  background: #ffffff !important; color: #2563eb !important;
  border: 1px solid #93c5fd !important; font-family: 'Inter', sans-serif !important;
  font-weight: 500 !important; border-radius: 8px !important; height: 44px !important;
}
button:not(.primary):hover { background: #eff6ff !important; }

/* ── accordion ── */
.gr-accordion {
  background: #ffffff !important;
  border: 1px solid #e5e7eb !important;
  border-radius: 8px !important;
  margin-bottom: 8px !important;
}

/* ── pipeline ── */
.pipeline-wrap { display: flex; flex-direction: column; gap: 12px; font-family: 'Inter', sans-serif; }

.step-card {
  border-left: 4px solid #2563eb;
  border-radius: 10px;
  padding: 16px 20px;
  background: #ffffff;
  box-shadow: 0 1px 4px rgba(0,0,0,0.07);
  animation: fadeSlide 0.25s ease forwards;
}
@keyframes fadeSlide {
  from { opacity: 0; transform: translateY(5px); }
  to   { opacity: 1; transform: translateY(0); }
}
.step-header { display: flex; align-items: flex-start; gap: 14px; margin-bottom: 12px; }
.step-badge {
  display: flex; align-items: center; gap: 7px;
  padding: 5px 12px; border-radius: 20px;
  white-space: nowrap; flex-shrink: 0;
  font-size: 10px; font-weight: 700; letter-spacing: 0.5px;
}
.step-icon { font-size: 15px; }
.step-num  { font-size: 10px; font-weight: 700; letter-spacing: 1px; }
.step-title { font-size: 14px; font-weight: 600; color: #111827; margin-bottom: 3px; }
.step-summary { font-size: 12px; font-weight: 500; }

/* ── text boxes ── */
.tbox { margin-top: 10px; }
.tbox-label {
  font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
  text-transform: uppercase; margin-bottom: 5px;
}
.tbox-pre {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 11px 14px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px; color: #1e293b; line-height: 1.7;
  white-space: pre-wrap; word-break: break-all;
  max-height: 140px; overflow-y: auto;
}
mark.ph {
  background: #dbeafe; color: #1d4ed8;
  border-radius: 4px; padding: 1px 5px;
  font-weight: 700; font-size: 11px;
}

/* ── entity table ── */
.ent-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
.ent-table th {
  text-align: left; font-size: 10px; font-weight: 700;
  letter-spacing: 0.7px; color: #6b7280; text-transform: uppercase;
  padding: 7px 10px; border-bottom: 2px solid #e5e7eb;
  background: #f9fafb;
}
.ent-table td { padding: 8px 10px; border-bottom: 1px solid #f3f4f6; vertical-align: middle; }
.ent-table tr:hover td { background: #f9fafb; }

code.ph-code {
  font-family: 'JetBrains Mono', monospace; color: #1d4ed8;
  font-size: 11px; font-weight: 600;
  background: #dbeafe; padding: 2px 7px; border-radius: 4px;
}
code.orig {
  font-family: 'JetBrains Mono', monospace; color: #b91c1c;
  font-size: 11px; font-weight: 600;
  background: #fee2e2; padding: 2px 7px; border-radius: 4px;
}
.chip-type {
  background: #f3e8ff; color: #6d28d9;
  font-size: 10px; font-weight: 700;
  padding: 2px 9px; border-radius: 10px;
}
.dim { font-size: 12px; color: #9ca3af; font-style: italic; margin-top: 8px; }

/* ── vault stats ── */
.vault-stats {
  display: flex; gap: 24px; margin-top: 14px;
  padding: 14px 18px;
  background: #f0f9ff;
  border-radius: 8px; border: 1px solid #bae6fd;
}
.vs-item { display: flex; flex-direction: column; align-items: center; gap: 2px; }
.vs-n { font-size: 24px; font-weight: 700; color: #0369a1; }
.vs-l { font-size: 10px; font-weight: 600; color: #64748b; letter-spacing: 0.5px; text-transform: uppercase; }
.vs-total .vs-n { color: #1d4ed8; font-size: 30px; }

/* ── summary panel ── */
.summary-panel { font-family: 'Inter', sans-serif; display: flex; flex-direction: column; gap: 4px; }
.sum-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 9px 4px; border-bottom: 1px solid #f3f4f6;
}
.sum-label { font-size: 12px; color: #6b7280; font-weight: 500; }
.sum-val { font-size: 13px; font-weight: 600; color: #111827; font-family: 'JetBrains Mono', monospace; }
.sum-val.ok { color: #15803d; }

.idle-state {
  display: flex; flex-direction: column; align-items: center;
  justify-content: center; padding: 80px 20px;
  font-family: 'Inter', sans-serif;
  background: #ffffff; border-radius: 10px;
  border: 2px dashed #e5e7eb;
}
.idle-icon  { font-size: 48px; margin-bottom: 14px; opacity: 0.6; }
.idle-title { font-size: 17px; font-weight: 600; color: #374151; margin-bottom: 6px; }
.idle-sub   { font-size: 13px; color: #9ca3af; }

.out-mono textarea {
  font-family: 'JetBrains Mono', monospace !important; font-size: 12px !important;
  color: #1e293b !important; background: #f8fafc !important;
  border-color: #e2e8f0 !important;
}
.log-box textarea {
  font-family: 'JetBrains Mono', monospace !important; font-size: 11px !important;
  color: #166534 !important; background: #f0fdf4 !important;
  border-color: #bbf7d0 !important; line-height: 1.6 !important;
}
"""

TOPBAR_HTML = """
<div class="topbar">
  <div class="topbar-icon">🔐</div>
  <div>
    <div class="topbar-title">PII Privacy Pipeline</div>
    <div class="topbar-subtitle">Mask → LLM → Rehydrate · Zero real PII to cloud · All processing on-prem</div>
  </div>
  <div class="topbar-badges">
    <span class="badge">Ollama Support</span>
    <span class="badge">On-Prem Only</span>
  </div>
</div>"""


# ══════════════════════════════════════════════════════════════════════════════
# GRADIO LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

with gr.Blocks(css=CSS, title="PII Privacy Pipeline") as demo:

    gr.HTML(TOPBAR_HTML)

    with gr.Row(equal_height=False):

        # ── LEFT: inputs ──────────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=340):

            # ── DETECTION MODE SELECTION ──────────────────────────────────────
            with gr.Group():
                gr.HTML('<div style="font-size:10px;font-weight:700;color:#6b7280;letter-spacing:1.2px;text-transform:uppercase;padding:14px 0 10px;border-bottom:1px solid #e5e7eb;margin-bottom:14px">🎯 Detection Mode</div>')
                detection_mode = gr.Radio(
                    choices=["ollama", "nlp"],
                    value="ollama",
                    label="Select PII Detection Method:",
                    info="Ollama: Fast LLM-based | NLP: Traditional ML pipeline"
                )

            # ── OLLAMA CONFIGURATION ──────────────────────────────────────────
            with gr.Group(visible=True) as ollama_config_group:
                gr.HTML('<div style="font-size:10px;font-weight:700;color:#6b7280;letter-spacing:1.2px;text-transform:uppercase;padding:14px 0 10px;border-bottom:1px solid #e5e7eb;margin-bottom:14px">🤖 Ollama Settings</div>')

                ollama_url = gr.Textbox(
                    label="Ollama URL",
                    value="http://localhost:11434",
                    placeholder="http://localhost:11434",
                    info="Enter the Ollama server URL"
                )

                ollama_model = gr.Dropdown(
                    choices=[
                        "qwen2.5:1.5b",
                        "qwen2.5-3b",
                        "qwen3-1.7b",
                        "phi-4-mini",
                        "gemma2-2b",
                        "llama3.2-3b",
                    ],
                    value="qwen2.5:1.5b",
                    label="Select Model:",
                    info="Choose an SLM model for PII detection"
                )

                test_conn_btn = gr.Button("🔌 Test Connection", size="sm", scale=1)
                conn_status = gr.Textbox(
                    label="Connection Status",
                    value="",
                    interactive=False,
                    show_label=False,
                    lines=1
                )

                use_ollama_for_response = gr.Checkbox(
                    label="Use Ollama for response generation",
                    value=True,
                    info="Generate responses using local LLM"
                )

            # ── NLP CONFIGURATION ─────────────────────────────────────────────
            with gr.Group(visible=False) as nlp_config_group:
                gr.HTML('<div style="font-size:10px;font-weight:700;color:#6b7280;letter-spacing:1.2px;text-transform:uppercase;padding:14px 0 10px;border-bottom:1px solid #e5e7eb;margin-bottom:14px">📚 NLP Configuration</div>')

                nlp_status = gr.Textbox(
                    label="Model Status",
                    value="Loading NLP models...",
                    interactive=False,
                    lines=3
                )

                preload_nlp_btn = gr.Button("📥 Preload NLP Models", size="sm", scale=1)

            # ── VISIBILITY TOGGLE ─────────────────────────────────────────────
            def update_config_visibility(mode):
                return (
                    gr.update(visible=(mode == "ollama")),  # ollama_config_group
                    gr.update(visible=(mode == "nlp")),      # nlp_config_group
                )

            detection_mode.change(
                fn=update_config_visibility,
                inputs=detection_mode,
                outputs=[ollama_config_group, nlp_config_group]
            )

            # ── TEST OLLAMA CONNECTION ────────────────────────────────────────
            def test_ollama_connection(url):
                config = get_config()
                config.ollama.url = url
                success, message = config.ollama.test_connection()
                return message

            test_conn_btn.click(
                fn=test_ollama_connection,
                inputs=ollama_url,
                outputs=conn_status
            )

            # ── PRELOAD NLP MODELS ────────────────────────────────────────────
            def preload_models():
                preload_all_models()
                info = get_model_info()
                return f"✅ Models Loaded\n{info.get('urdu_nastaliq', '')}\n{info.get('spacy_english', '')}"

            preload_nlp_btn.click(
                fn=preload_models,
                outputs=nlp_status
            )


            with gr.Group():
                gr.HTML('<div style="font-size:10px;font-weight:700;color:#6b7280;letter-spacing:1.2px;text-transform:uppercase;padding:14px 0 10px;border-bottom:1px solid #e5e7eb;margin-bottom:14px">📝 Customer Message</div>')
                text_input = gr.Textbox(
                    label="Input text (may contain PII)",
                    placeholder="e.g. mera naam Ahmed Ali hai, CNIC 35201-1234567-1...",
                    lines=7,
                )
                instruction = gr.Textbox(
                    label="Instruction to LLM",
                    value="Respond helpfully to this banking customer in their language.",
                    lines=2,
                )
                with gr.Row():
                    run_btn   = gr.Button("▶  Run Pipeline", variant="primary", scale=4)
                    clear_btn = gr.Button("Clear", scale=1)

            with gr.Accordion("📊 Run Summary", open=True):
                summary_out = gr.HTML(_idle_summary())

        # ── RIGHT: outputs ────────────────────────────────────────────────────
        with gr.Column(scale=2):

            gr.HTML('<div style="font-size:10px;font-weight:700;color:#6b7280;letter-spacing:1.2px;text-transform:uppercase;padding:14px 0 12px">🔄 Pipeline — Step by Step</div>')

            pipeline_html_out = gr.HTML(value=_idle_html())

            with gr.Row(equal_height=True):
                with gr.Accordion("🛡️ Masked text — what the LLM receives", open=False):
                    masked_out = gr.Textbox(
                        lines=5, interactive=False, show_label=False,
                        placeholder="Masked query appears here...",
                        elem_classes=["out-mono"],
                    )
                with gr.Accordion("✅ Final response — rehydrated on-prem", open=True):
                    final_out = gr.Textbox(
                        lines=6, interactive=False, show_label=False,
                        placeholder="Final personalised response appears here...",
                        elem_classes=["out-mono"],
                    )

            with gr.Accordion("📋 Pipeline Logs", open=False):
                logs_out = gr.Textbox(
                    lines=10, interactive=False, show_label=False,
                    placeholder="Pipeline execution logs appear here...",
                    elem_classes=["out-mono"],
                )

            with gr.Accordion("⚙️ Active Configuration", open=False):
                config_out = gr.HTML(
                    value=_get_config_html_display(),
                    label="Current Configuration"
                )

    # ── events ────────────────────────────────────────────────────────────────
    run_btn.click(
        fn=process,
        inputs=[text_input, instruction, detection_mode, ollama_url, ollama_model, use_ollama_for_response],
        outputs=[pipeline_html_out, masked_out, final_out, summary_out, logs_out, config_out],
    )
    clear_btn.click(
        fn=lambda: ("", "Respond helpfully to this banking customer in their language."),
        outputs=[text_input, instruction],
    )

if __name__ == "__main__":
    import os
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        show_error=True,
    )
