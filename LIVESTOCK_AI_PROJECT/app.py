import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai_assistant import get_ai_guidance
from src.class_names import (
    KNOWLEDGE_BASE,
    MODEL_PATHS,
    MODEL_PERFORMANCE,
    MODEL_SUMMARY,
    SYMPTOM_OPTIONS,
)
from src.predict import get_confidence_status, load_model, predict_image
from src.utils import (
    clear_prediction_history,
    format_label,
    generate_basic_alerts,
    get_disease_info,
    get_risk_level,
    load_prediction_history,
    map_symptoms_to_diseases,
    save_prediction_log,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AgriGuard AI",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Dashboard",
    "Upload Diagnosis",
    "Live Camera / Surveillance",
    "Health Routine Tracker",
    "Symptom Checker",
    "Disease Knowledge Base",
    "AI Vet Assistant",
    "Model Performance",
    "Prediction History",
    "About",
]


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
def inject_custom_css(is_dark=True):
    if is_dark:
        bg_gradient = "linear-gradient(165deg, #090d16 0%, #111827 50%, #070a13 100%)"
        card_bg = "#1f2937"
        card_border = "rgba(55, 65, 81, 0.6)"
        text_color = "#f3f4f6"
        text_muted = "#9ca3af"
        sidebar_bg = "linear-gradient(180deg, #070a13 0%, #0f172a 100%)"
        sidebar_border = "#1e293b"
        sidebar_text = "#9ca3af"
        sidebar_hover_bg = "rgba(255, 255, 255, 0.06)"
        sidebar_hover_text = "#ffffff"
        sidebar_logo_text = "#ffffff"
        card_shadow = "0 10px 30px rgba(0, 0, 0, 0.3)"
        glow = "0 0 15px rgba(16, 185, 129, 0.2)"
        ai_card_bg = "linear-gradient(135deg, #1e293b 0%, #0f172a 100%)"
        ai_card_border = "rgba(99, 102, 241, 0.3)"
        ai_text = "#e0e7ff"
        alert_green_bg = "rgba(16, 185, 129, 0.1)"
        alert_green_border = "rgba(16, 185, 129, 0.3)"
        alert_green_text = "#34d399"
        alert_yellow_bg = "rgba(245, 158, 11, 0.1)"
        alert_yellow_border = "rgba(245, 158, 11, 0.3)"
        alert_yellow_text = "#fbbf24"
        alert_red_bg = "rgba(239, 68, 68, 0.1)"
        alert_red_border = "rgba(239, 68, 68, 0.3)"
        alert_red_text = "#f87171"
        input_bg = "#374151"
        input_border = "#4b5563"
        input_text = "#f3f4f6"
    else:
        bg_gradient = "linear-gradient(165deg, #f8fafc 0%, #f1f5f9 50%, #f8fafc 100%)"
        card_bg = "#ffffff"
        card_border = "#e2e8f0"
        text_color = "#0f172a"
        text_muted = "#64748b"
        sidebar_bg = "#ffffff"
        sidebar_border = "#e2e8f0"
        sidebar_text = "#475569"
        sidebar_hover_bg = "#f1f5f9"
        sidebar_hover_text = "#0f172a"
        sidebar_logo_text = "#0f172a"
        card_shadow = "0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.05)"
        glow = "0 0 15px rgba(16, 185, 129, 0.15)"
        ai_card_bg = "linear-gradient(135deg, #f0f4ff 0%, #e8eeff 100%)"
        ai_card_border = "#c5cae9"
        ai_text = "#1e1b4b"
        alert_green_bg = "#d8f3dc"
        alert_green_border = "#40916c"
        alert_green_text = "#1b4332"
        alert_yellow_bg = "#fff3cd"
        alert_yellow_border = "#e9c46a"
        alert_yellow_text = "#5c4a00"
        alert_red_bg = "#f8d7da"
        alert_red_border = "#dc3545"
        alert_red_text = "#842029"
        input_bg = "#ffffff"
        input_border = "#cbd5e1"
        input_text = "#0f172a"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

        :root {{
            --bg-gradient: {bg_gradient};
            --card-bg: {card_bg};
            --card-border: {card_border};
            --text-color: {text_color};
            --text-muted: {text_muted};
            --sidebar-bg: {sidebar_bg};
            --sidebar-border: {sidebar_border};
            --sidebar-text: {sidebar_text};
            --sidebar-hover-bg: {sidebar_hover_bg};
            --sidebar-hover-text: {sidebar_hover_text};
            --sidebar-logo-text: {sidebar_logo_text};
            --card-shadow: {card_shadow};
            --glow: {glow};
            --ai-card-bg: {ai_card_bg};
            --ai-card-border: {ai_card_border};
            --ai-text: {ai_text};
            --alert-green-bg: {alert_green_bg};
            --alert-green-border: {alert_green_border};
            --alert-green-text: {alert_green_text};
            --alert-yellow-bg: {alert_yellow_bg};
            --alert-yellow-border: {alert_yellow_border};
            --alert-yellow-text: {alert_yellow_text};
            --alert-red-bg: {alert_red_bg};
            --alert-red-border: {alert_red_border};
            --alert-red-text: {alert_red_text};
            --input-bg: {input_bg};
            --input-border: {input_border};
            --input-text: {input_text};
            
            --primary: #10b981;
            --primary-hover: #059669;
            --font-family: 'Outfit', sans-serif;
            --border-radius-sm: 8px;
            --border-radius-md: 16px;
            --border-radius-lg: 24px;
            --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }}

        html, body, [data-testid="stAppViewContainer"] {{
            font-family: var(--font-family) !important;
            background: var(--bg-gradient) !important;
            color: var(--text-color) !important;
        }}

        h1, h2, h3, h4, h5, h6, p, label, .stMarkdown {{
            font-family: var(--font-family) !important;
            color: var(--text-color);
        }}
        
        [data-testid="stHeader"] {{
            background-color: transparent !important;
        }}

        [data-testid="stSidebar"] {{
            background: var(--sidebar-bg) !important;
            border-right: 1px solid var(--sidebar-border) !important;
            box-shadow: 4px 0 15px rgba(0, 0, 0, 0.05);
        }}
        [data-testid="stSidebar"] > div {{
            padding-top: 0.6rem !important;
        }}
        [data-testid="stSidebar"] > div[class*="st-emotion-cache"] {{
            padding-top: 0.6rem !important;
        }}
        div[data-testid="stSidebarUserContent"] {{
            padding-top: 0 !important;
            padding-bottom: 0 !important;
        }}
        [data-testid="stSidebar"] h2 {{
            margin: 0 !important;
            padding-top: 0.1rem !important;
            padding-bottom: 0.1rem !important;
            padding-left: 0.5rem !important;
            font-size: 1.35rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em !important;
            line-height: 2.2rem !important; /* Vertically aligns with the 2.2rem collapse button */
            background: linear-gradient(135deg, var(--primary) 0%, #3b82f6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: inline-block;
            vertical-align: middle !important;
        }}
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] .stMarkdown {{
            color: var(--sidebar-text) !important;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: var(--sidebar-border) !important;
            margin-top: 0.2rem !important;
            margin-bottom: 0.6rem !important;
        }}
        div[data-testid="stRadio"] {{
            margin-top: 0 !important;
            padding-top: 0 !important;
        }}
        [data-testid="stSidebar"] h1, 
        [data-testid="stSidebar"] h2, 
        [data-testid="stSidebar"] h3 {{
            color: var(--sidebar-logo-text) !important;
            font-weight: 700;
        }}

        .stSelectbox div[data-baseweb="select"] {{
            background-color: var(--input-bg) !important;
            border: 1px solid var(--input-border) !important;
            border-radius: var(--border-radius-sm) !important;
            color: var(--input-text) !important;
        }}
        .stSelectbox div[data-baseweb="select"] * {{
            color: var(--input-text) !important;
            background-color: transparent !important;
        }}
        div[role="listbox"] {{
            background-color: var(--card-bg) !important;
            border: 1px solid var(--border-color) !important;
            color: var(--text-color) !important;
        }}
        div[role="option"] {{
            color: var(--text-color) !important;
        }}
        div[role="option"]:hover, div[role="option"][aria-selected="true"] {{
            background-color: var(--primary) !important;
            color: white !important;
        }}

        .stTextArea textarea, .stTextInput input, .stNumberInput input {{
            background-color: var(--input-bg) !important;
            border: 1px solid var(--input-border) !important;
            border-radius: var(--border-radius-sm) !important;
            color: var(--input-text) !important;
        }}
        
        .stButton > button {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-hover) 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: var(--border-radius-sm) !important;
            padding: 0.6rem 1.6rem !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.2) !important;
            transition: var(--transition) !important;
            width: auto;
        }}
        .stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4) !important;
            color: #ffffff !important;
        }}
        .stButton > button:active {{
            transform: translateY(0);
        }}

        .stButton button[kind="secondary"] {{
            background: transparent !important;
            border: 1px solid var(--border-color) !important;
            color: var(--text-color) !important;
            box-shadow: none !important;
        }}
        .stButton button[kind="secondary"]:hover {{
            background: var(--border-color) !important;
            color: var(--text-color) !important;
            transform: translateY(-2px);
        }}

        section[data-testid="stFileUploader"] {{
            background-color: var(--card-bg) !important;
            border: 2px dashed var(--input-border) !important;
            border-radius: var(--border-radius-md) !important;
            padding: 1.5rem !important;
            transition: var(--transition) !important;
        }}
        section[data-testid="stFileUploader"]:hover {{
            border-color: var(--primary) !important;
        }}
        
        /* High specificity styles for uploader button text color in all states */
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] button,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] [data-testid="baseButton-secondary"],
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] [data-testid="baseButton-secondary"] {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-hover) 100%) !important;
            background-color: var(--primary) !important;
            border: none !important;
            border-radius: var(--border-radius-sm) !important;
            padding: 0.5rem 1.2rem !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 10px rgba(16, 185, 129, 0.15) !important;
            transition: var(--transition) !important;
        }}

        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button *,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] button *,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] [data-testid="baseButton-secondary"] *,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] [data-testid="baseButton-secondary"] * {{
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }}

        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button:hover,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] button:hover,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] [data-testid="baseButton-secondary"]:hover,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] [data-testid="baseButton-secondary"]:hover {{
            background: var(--primary-hover) !important;
            background-color: var(--primary-hover) !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 15px rgba(16, 185, 129, 0.25) !important;
        }}

        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] button:hover *,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] button:hover *,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] [data-testid="baseButton-secondary"]:hover *,
        html body [data-testid="stAppViewContainer"] [data-testid="stFileUploaderDropzone"] [data-testid="baseButton-secondary"]:hover * {{
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }}

        .stDataFrame, div[data-testid="stTable"] {{
            background-color: var(--card-bg) !important;
            border: 1px solid var(--card-border) !important;
            border-radius: var(--border-radius-md) !important;
            overflow: hidden !important;
        }}

        .hero-card {{
            background: linear-gradient(135deg, #064e3b 0%, #065f46 50%, #0f766e 100%);
            color: white !important;
            padding: 2.5rem;
            border-radius: var(--border-radius-lg);
            box-shadow: 0 15px 45px rgba(6, 78, 59, 0.25);
            margin-bottom: 2rem;
            border: 1px solid rgba(16, 185, 129, 0.2);
            position: relative;
            overflow: hidden;
        }}
        .hero-card h1 {{ color: #ffffff !important; font-size: 2.8rem; margin: 0; font-weight: 800; letter-spacing: -0.02em; }}
        .hero-card p {{ color: rgba(255,255,255,0.9); margin: 0.5rem 0 0; font-size: 1.15rem; font-weight: 400; }}

        .disclaimer-banner {{
            background: var(--alert-yellow-bg) !important;
            border-left: 4px solid var(--warning) !important;
            padding: 1rem 1.5rem;
            border-radius: var(--border-radius-sm);
            color: var(--alert-yellow-text) !important;
            font-size: 0.95rem;
            margin: 1rem 0 2rem;
            box-shadow: var(--card-shadow);
            border-top: 1px solid var(--alert-yellow-border);
            border-right: 1px solid var(--alert-yellow-border);
            border-bottom: 1px solid var(--alert-yellow-border);
        }}

        .metric-card {{
            background-color: var(--card-bg) !important;
            border-radius: var(--border-radius-md);
            padding: 1.5rem;
            box-shadow: var(--card-shadow);
            border: 1px solid var(--card-border) !important;
            height: 100%;
            transition: var(--transition);
        }}
        .metric-card:hover {{
            transform: translateY(-4px);
            border-color: var(--primary) !important;
        }}
        .metric-card h4 {{ color: var(--text-muted) !important; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; margin: 0 0 0.5rem; }}
        .metric-card .value {{ font-size: 1.8rem; font-weight: 700; color: var(--text-color); }}

        .model-card {{
            background-color: var(--card-bg) !important;
            border-radius: var(--border-radius-md);
            padding: 1.6rem;
            box-shadow: var(--card-shadow);
            border: 1px solid var(--card-border) !important;
            border-top: 4px solid var(--primary) !important;
            height: 100%;
            transition: var(--transition);
        }}
        .model-card:hover {{
            transform: translateY(-5px);
            border-color: var(--primary) !important;
        }}
        .model-card h3 {{ color: var(--text-color) !important; margin: 0 0 0.75rem; font-size: 1.25rem; font-weight: 700; }}
        .model-card .acc {{ font-size: 2.2rem; font-weight: 800; color: var(--primary); }}
        .model-card p {{ color: var(--text-color) !important; margin: 0.5rem 0 !important; font-size: 0.95rem; }}
        .model-card p strong {{ color: var(--text-color) !important; }}
        .model-card p em {{ color: var(--text-muted) !important; }}
        .model-card span {{ display: inline-block; margin-top: 0.5rem; }}

        .workflow-card {{
            background-color: var(--card-bg) !important;
            border-radius: var(--border-radius-md);
            padding: 1.25rem;
            text-align: center;
            box-shadow: var(--card-shadow);
            border: 1px solid var(--card-border) !important;
            height: 100%;
            transition: var(--transition);
        }}
        .workflow-card:hover {{
            transform: translateY(-3px);
            border-color: var(--primary) !important;
        }}
        .workflow-card .step-num {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-hover) 100%);
            color: white;
            width: 36px; height: 36px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 10px rgba(16, 185, 129, 0.3);
        }}
        .workflow-card p {{
            color: var(--text-color);
            margin: 0;
            font-size: 0.9rem;
            font-weight: 500;
        }}

        .page-header {{
            margin-bottom: 2rem;
            border-bottom: 1px solid var(--card-border);
            padding-bottom: 1rem;
        }}
        .page-header h2 {{ color: var(--text-color) !important; font-size: 2rem; margin: 0; font-weight: 800; letter-spacing: -0.01em; }}
        .page-header p {{ color: var(--text-muted); margin: 0.5rem 0 0; font-size: 1.05rem; }}

        .badge-low {{ background: rgba(16, 185, 129, 0.15) !important; color: #10b981 !important; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700; display: inline-block; border: 1px solid rgba(16, 185, 129, 0.2); }}
        .badge-medium {{ background: rgba(245, 158, 11, 0.15) !important; color: #f59e0b !important; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700; display: inline-block; border: 1px solid rgba(245, 158, 11, 0.2); }}
        .badge-high {{ background: rgba(239, 68, 68, 0.15) !important; color: #ef4444 !important; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700; display: inline-block; border: 1px solid rgba(239, 68, 68, 0.2); }}
        .badge-prototype {{ background: rgba(139, 92, 246, 0.15) !important; color: #8b5cf6 !important; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700; display: inline-block; border: 1px solid rgba(139, 92, 246, 0.2); }}
        .badge-excellent {{ background: rgba(16, 185, 129, 0.2) !important; color: #059669 !important; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700; display: inline-block; border: 1px solid rgba(16, 185, 129, 0.3); }}
        .badge-strong {{ background: rgba(16, 185, 129, 0.15) !important; color: #10b981 !important; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 700; display: inline-block; border: 1px solid rgba(16, 185, 129, 0.2); }}

        .result-card {{
            background-color: var(--card-bg);
            border-radius: var(--border-radius-md);
            padding: 1.8rem;
            box-shadow: var(--card-shadow);
            border-left: 5px solid var(--primary);
            border-top: 1px solid var(--card-border);
            border-right: 1px solid var(--card-border);
            border-bottom: 1px solid var(--card-border);
            margin: 1.5rem 0;
        }}
        .result-card h4 {{ color: var(--primary) !important; margin-top: 0; font-weight: 700; font-size: 1.15rem; }}

        .disease-kb-card {{
            background-color: var(--card-bg);
            border-radius: var(--border-radius-md);
            padding: 1.5rem;
            box-shadow: var(--card-shadow);
            border: 1px solid var(--card-border);
            margin-bottom: 1rem;
            height: 100%;
            transition: var(--transition);
        }}
        .disease-kb-card:hover {{
            transform: translateY(-4px);
            border-color: var(--primary);
        }}
        .disease-kb-card h4 {{ color: var(--text-color) !important; margin: 0 0 0.75rem; font-weight: 700; font-size: 1.2rem; }}
        .disease-kb-card p {{ color: var(--text-color) !important; margin: 0.4rem 0 !important; font-size: 0.95rem; }}
        .disease-kb-card p strong {{ color: var(--text-color) !important; }}

        .ai-guidance-card {{
            background: var(--ai-card-bg);
            border: 1px solid var(--ai-card-border);
            border-radius: var(--border-radius-md);
            padding: 1.8rem;
            margin-top: 1.5rem;
            box-shadow: 0 8px 30px rgba(99, 102, 241, 0.15);
            color: var(--ai-text);
        }}
        .ai-guidance-card h4 {{ color: #818cf8 !important; margin: 0 0 1rem; font-weight: 700; font-size: 1.25rem; }}

        .alert-card-green {{
            background: var(--alert-green-bg) !important;
            border-left: 5px solid var(--success) !important;
            padding: 1.25rem;
            border-radius: var(--border-radius-sm);
            color: var(--alert-green-text) !important;
            border-top: 1px solid var(--alert-green-border);
            border-right: 1px solid var(--alert-green-border);
            border-bottom: 1px solid var(--alert-green-border);
        }}
        .alert-card-yellow {{
            background: var(--alert-yellow-bg) !important;
            border-left: 5px solid var(--warning) !important;
            padding: 1.25rem;
            border-radius: var(--border-radius-sm);
            color: var(--alert-yellow-text) !important;
            border-top: 1px solid var(--alert-yellow-border);
            border-right: 1px solid var(--alert-yellow-border);
            border-bottom: 1px solid var(--alert-yellow-border);
        }}
        .alert-card-red {{
            background: var(--alert-red-bg) !important;
            border-left: 5px solid var(--danger) !important;
            padding: 1.25rem;
            border-radius: var(--border-radius-sm);
            color: var(--alert-red-text) !important;
            border-top: 1px solid var(--alert-red-border);
            border-right: 1px solid var(--alert-red-border);
            border-bottom: 1px solid var(--alert-red-border);
        }}

        .image-preview-card {{
            background-color: var(--card-bg);
            border-radius: var(--border-radius-md);
            padding: 1rem;
            box-shadow: var(--card-shadow);
            border: 1px solid var(--card-border);
            text-align: center;
        }}

        .app-footer {{
            text-align: center;
            color: var(--text-muted);
            font-size: 0.85rem;
            padding: 2.5rem 0 1rem;
            margin-top: 3rem;
            border-top: 1px solid var(--card-border);
        }}

        .quick-action {{
            background-color: var(--card-bg) !important;
            border-radius: var(--border-radius-md);
            padding: 1.5rem;
            text-align: center;
            box-shadow: var(--card-shadow);
            border: 2px solid var(--card-border);
            cursor: pointer;
            transition: var(--transition);
        }}
        .quick-action:hover {{ 
            border-color: var(--primary); 
            box-shadow: 0 10px 25px rgba(16, 185, 129, 0.15); 
            transform: translateY(-3px);
        }}

        div[data-testid="stHorizontalBlock"] {{
            gap: 1.5rem !important;
        }}

        div[data-baseweb="select"] span[data-role="tag"] {{
            background-color: var(--primary) !important;
            color: white !important;
            border-radius: var(--border-radius-sm) !important;
        }}
        div[data-baseweb="select"] span[data-role="tag"] button {{
            color: white !important;
        }}

        div[data-testid="stProgress"] > div > div > div > div {{
            background-color: var(--primary) !important;
        }}

        div[data-testid="stSlider"] [data-baseweb="slider"] > div {{
            background-color: var(--primary) !important;
        }}
        div[data-testid="stSlider"] [role="slider"] {{
            background-color: var(--primary) !important;
            border-color: var(--primary) !important;
        }}

        /* Clinic Management System Sidebar Menu style */
        div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {{
            display: none !important;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label {{
            background-color: transparent !important;
            border-radius: var(--border-radius-sm) !important;
            padding: 0.6rem 1rem !important;
            margin-bottom: 0.4rem !important;
            width: 100% !important;
            display: flex !important;
            align-items: center !important;
            transition: var(--transition) !important;
            cursor: pointer !important;
            border: 1px solid transparent !important;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label:has(input[type="radio"]:checked) {{
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-hover) 100%) !important;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25) !important;
            border-color: rgba(16, 185, 129, 0.3) !important;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label:has(input[type="radio"]:checked) * {{
            color: #ffffff !important;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label:hover {{
            background-color: var(--sidebar-hover-bg) !important;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label:hover * {{
            color: var(--sidebar-hover-text) !important;
        }}
        div[data-testid="stRadio"] div[role="radiogroup"] label * {{
            color: var(--sidebar-text) !important;
            font-size: 0.95rem !important;
            font-weight: 500 !important;
            margin: 0 !important;
            transition: var(--transition) !important;
        }}

        /* Clinic System Sidebar Settings Button styling */
        [data-testid="stSidebar"] .stButton > button {{
            background: transparent !important;
            border: 1px solid var(--sidebar-border) !important;
            color: var(--sidebar-text) !important;
            border-radius: var(--border-radius-sm) !important;
            padding: 0.6rem 1rem !important;
            width: 100% !important;
            font-weight: 500 !important;
            box-shadow: none !important;
            transition: var(--transition) !important;
            text-align: left !important;
            display: flex !important;
            align-items: center !important;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
            background-color: var(--sidebar-hover-bg) !important;
            color: var(--sidebar-hover-text) !important;
            border-color: transparent !important;
        }}
        [data-testid="stSidebar"] div[data-testid="stSelectbox"] label {{
            color: var(--sidebar-text) !important;
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
        }}

        /* Dynamic styling for collapse button arrow with high specificity */
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"],
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"] *,
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"] svg,
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"] svg *,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"],
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"] *,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"] svg,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"] svg * {{
            color: var(--sidebar-text) !important;
            fill: var(--sidebar-text) !important;
        }}

        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"]:hover,
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"]:hover *,
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"]:hover svg,
        html body [data-testid="stAppViewContainer"] button[data-testid="stSidebarCollapseButton"]:hover svg *,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"]:hover,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"]:hover *,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"]:hover svg,
        html body [data-testid="stAppViewContainer"] [data-testid="collapsedControl"]:hover svg * {{
            color: var(--primary) !important;
            fill: var(--primary) !important;
        }}

        div[data-testid="stCheckbox"] div[role="checkbox"] {{
            border-color: var(--primary) !important;
        }}
        div[data-testid="stCheckbox"] div[role="checkbox"][aria-checked="true"] {{
            background-color: var(--primary) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        '<div class="app-footer">AgriGuard AI — AI-assisted early warning system for livestock health.</div>',
        unsafe_allow_html=True,
    )


def risk_badge_html(risk):
    r = risk.lower()
    if r == "low":
        cls = "badge-low"
    elif r == "high":
        cls = "badge-high"
    else:
        cls = "badge-medium"
    return f'<span class="{cls}">{risk} Risk</span>'


def status_badge_html(status):
    s = status.lower()
    if "prototype" in s:
        return f'<span class="badge-prototype">{status}</span>'
    if "very strong" in s or "excellent" in s:
        return f'<span class="badge-excellent">{status}</span>'
    return f'<span class="badge-strong">{status}</span>'


def page_header(title, description):
    st.markdown(
        f'<div class="page-header"><h2>{title}</h2><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def disclaimer_banner():
    pass


@st.cache_resource
def get_cached_model(animal_type):
    model_path = PROJECT_ROOT / MODEL_PATHS[animal_type]
    if not model_path.exists():
        return None, None, None, str(model_path)
    model, class_names, device = load_model(str(model_path))
    return model, class_names, device, None


def render_prediction_result(
    animal_type,
    label,
    confidence,
    source,
    notes_key="notes",
    show_ai_button=True,
):
    display_label = format_label(label)
    risk = get_risk_level(label)
    conf_status = get_confidence_status(confidence)
    description, recommendation = get_disease_info(label)

    st.markdown(
        f'<div class="metric-card" style="margin-bottom: 1.25rem;">'
        f'<h4>Prediction</h4>'
        f'<div class="value" style="font-size: 2.2rem; line-height: 1.2; font-weight: 800; background: linear-gradient(135deg, var(--primary) 0%, #3b82f6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; display: inline-block;">{display_label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="metric-card"><h4>Confidence</h4><div class="value">{confidence}%</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><h4>Risk Level</h4><div class="value">{risk_badge_html(risk)}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="metric-card" style="margin-top: 1.25rem;">'
        f'<h4>Confidence Status</h4>'
        f'<div class="value" style="font-size: 1.5rem; font-weight: 700; line-height: 1.2;">{conf_status}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if animal_type == "Goat":
        st.markdown(
            '<span class="badge-prototype">Prototype visual screening model — limited dataset</span>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="result-card">'
        f"<h4 style='color:#1b4332;margin-top:0;'>Disease Information</h4>"
        f"<p>{description}</p>"
        f"<h4 style='color:#1b4332;'>Recommendation</h4>"
        f"<p>{recommendation}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    log_id = f"{source}_{animal_type}_{label}_{confidence}"
    if st.session_state.get("last_logged") != log_id:
        save_prediction_log(animal_type, label, display_label, confidence, risk, source)
        st.session_state["last_logged"] = log_id

    if show_ai_button:
        notes = st.session_state.get(notes_key, "")
        if st.button("🤖 Ask AI for Care Guidance", key=f"ai_btn_{source}_{animal_type}"):
            with st.spinner("Consulting AI assistant..."):
                response = get_ai_guidance(
                    animal_type,
                    display_label,
                    confidence=confidence,
                    user_notes=notes,
                    context_type="diagnosis",
                )
            st.session_state[f"ai_response_{source}"] = response

        if st.session_state.get(f"ai_response_{source}"):
            st.markdown(
                f'<div class="ai-guidance-card"><h4>🤖 AI Care Guidance</h4>'
                f'<div style="white-space:pre-wrap;">{st.session_state[f"ai_response_{source}"]}</div></div>',
                unsafe_allow_html=True,
            )
def set_page(page_name):
    st.session_state["navigation"] = page_name


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard():
    st.markdown(
        """
        <div class="hero-card">
            <h1>AgriGuard AI</h1>
            <p><strong>Multimodal Livestock Health Surveillance System</strong></p>
            <p style="margin-top:0.75rem;opacity:0.95;">
            AI-powered early warning platform for cattle, poultry and goat disease screening.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    disclaimer_banner()
    st.markdown(
        "<p>An AI-assisted early-warning platform for livestock health monitoring using "
        "image classification, routine tracking, and intelligent care guidance.</p>",
        unsafe_allow_html=True,
    )

    st.subheader("Model Summary")
    cols = st.columns(3)
    for i, (name, info) in enumerate(MODEL_SUMMARY.items()):
        with cols[i]:
            st.markdown(
                f"""
                <div class="model-card">
                    <h3>{info['icon']} {name} Model</h3>
                    <div class="acc">{info['accuracy']}%</div>
                    <p style="color:#6b7280;margin:0.5rem 0;">Accuracy</p>
                    <p><strong>Diseases:</strong> {info['diseases']}</p>
                    <p>{status_badge_html(info['status'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Screening Workflow")
    wf_cols = st.columns(6)
    steps = [
        "Select animal",
        "Upload or capture",
        "AI prediction",
        "Confidence & risk",
        "AI care guidance",
        "Save history",
    ]
    for i, step in enumerate(steps):
        with wf_cols[i]:
            st.markdown(
                f'<div class="workflow-card"><div class="step-num">{i+1}</div><p style="margin:0;font-size:0.85rem;">{step}</p></div>',
                unsafe_allow_html=True,
            )

    st.subheader("Quick Actions")
    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        st.button("📷 Upload Diagnosis", use_container_width=True, on_click=set_page, args=("Upload Diagnosis",))
    with qa2:
        st.button("📹 Live Camera", use_container_width=True, on_click=set_page, args=("Live Camera / Surveillance",))
    with qa3:
        st.button("🤖 AI Vet Assistant", use_container_width=True, on_click=set_page, args=("AI Vet Assistant",))


def page_upload_diagnosis():
    page_header("📷 Upload Diagnosis", "Upload a livestock image for AI-based disease screening.")
    disclaimer_banner()

    animal_type = st.selectbox("Animal Type", ["Cattle", "Poultry", "Goat"])
    uploaded = st.file_uploader("Upload image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

    notes = st.text_area("Optional notes or observed symptoms", key="notes_upload")

    if uploaded:
        image = Image.open(uploaded)
        col_img, col_res = st.columns([1, 1])
        with col_img:
            st.markdown('<div class="image-preview-card">', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        model, class_names, device, err = get_cached_model(animal_type)
        if err:
            st.error(f"Model file not found: `{err}`. Place trained .pth files in the models/ folder.")
            return

        with col_res:
            with st.spinner("Analyzing image with AI model..."):
                label, confidence = predict_image(image, model, class_names, device)
            st.session_state["notes"] = notes
            render_prediction_result(
                animal_type, label, confidence, "upload", notes_key="notes_upload"
            )


def page_live_camera():
    page_header(
        "📹 Live Camera / Surveillance",
        "Capture a frame from your laptop camera for real-time AI screening.",
    )
    disclaimer_banner()
    st.info(
        "For real farm surveillance, IP camera/CCTV integration can be added in future versions."
    )

    animal_type = st.selectbox("Animal Type", ["Cattle", "Poultry", "Goat"], key="cam_animal")
    st.markdown(
        "This demo surveillance mode uses your laptop camera to capture a frame "
        "and analyze it using the selected AI model."
    )

    camera_photo = st.camera_input("Capture livestock image")
    notes = st.text_area("Optional notes", key="notes_camera")

    if camera_photo:
        image = Image.open(camera_photo)
        st.markdown('<div class="image-preview-card">', unsafe_allow_html=True)
        st.image(image, use_container_width=True, width=400)
        st.markdown("</div>", unsafe_allow_html=True)

        model, class_names, device, err = get_cached_model(animal_type)
        if err:
            st.error(f"Model file not found: `{err}`")
            return

        with st.spinner("Analyzing captured frame..."):
            label, confidence = predict_image(image, model, class_names, device)
        st.session_state["notes"] = notes
        render_prediction_result(
            animal_type, label, confidence, "camera", notes_key="notes_camera"
        )


def page_health_routine():
    page_header(
        "📊 Health Routine Tracker",
        "Monitor daily health metrics and detect warning patterns.",
    )
    disclaimer_banner()

    animal_type = st.selectbox("Animal Type", ["Cattle", "Poultry", "Goat"], key="routine_animal")

    c1, c2 = st.columns(2)
    with c1:
        temperature = st.number_input("Temperature (°C)", min_value=35.0, max_value=45.0, value=38.5, step=0.1)
        feed = st.slider("Feed intake level", 0, 100, 75)
        water = st.slider("Water intake level", 0, 100, 80)
    with c2:
        activity = st.slider("Activity level", 0, 100, 70)
        if animal_type in ("Cattle", "Goat"):
            production = st.slider("Milk production level", 0, 100, 70)
            prod_label = "milk"
        else:
            production = st.slider("Egg production level", 0, 100, 70)
            prod_label = "egg"

    # if st.button("Analyze Routine", type="primary"):
    #     alerts = generate_basic_alerts(animal_type, temperature, feed, water, activity, production)
    #     st.session_state["routine_alerts"] = alerts
    #     st.session_state["routine_animal"] = animal_type
    #     st.session_state["routine_data"] = {
    #         "temperature": temperature,
    #         "feed": feed,
    #         "water": water,
    #         "activity": activity,
    #         "production": production,
    #         "prod_label": prod_label,
    #     }

    if st.button("Analyze Routine", type="primary"):
         alerts = generate_basic_alerts(animal_type, temperature, feed, water, activity, production)

         st.session_state["routine_alerts"] = alerts
         st.session_state["routine_selected_animal"] = animal_type
         st.session_state["routine_data"] = {
           "temperature": temperature,
            "feed": feed,
            "water": water,
            "activity": activity,
            "production": production,
            "prod_label": prod_label,
    }

    alerts = st.session_state.get("routine_alerts", [])
    if alerts is not None and st.session_state.get("routine_data"):
        n = len(alerts)
        if n == 0:
            st.markdown(
                '<div class="alert-card-green"><strong>✅ Routine looks normal</strong><br>'
                "All monitored parameters are within expected ranges.</div>",
                unsafe_allow_html=True,
            )
        elif n <= 2:
            st.markdown(
                '<div class="alert-card-yellow"><strong>⚠️ Warning signs detected</strong></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="alert-card-red"><strong>🚨 High risk pattern detected</strong></div>',
                unsafe_allow_html=True,
            )

        for alert in alerts:
            st.markdown(
                f'<div class="metric-card" style="margin:0.5rem 0;"><p style="margin:0;">⚠️ {alert}</p></div>',
                unsafe_allow_html=True,
            )

        if st.button("🤖 Ask AI about these routine changes"):
            data = st.session_state["routine_data"]
            notes_text = (
                f"Temperature: {data['temperature']}°C, Feed: {data['feed']}%, "
                f"Water: {data['water']}%, Activity: {data['activity']}%, "
                f"{data['prod_label'].title()} production: {data['production']}%. "
                f"Alerts: {'; '.join(alerts) if alerts else 'None — routine normal'}"
            )
            with st.spinner("Consulting AI assistant..."):
                response = get_ai_guidance(
                    st.session_state.get("routine_animal", animal_type),
                    "Routine health monitoring",
                    user_notes=notes_text,
                    context_type="routine",
                )
            st.markdown(
                f'<div class="ai-guidance-card"><h4>🤖 AI Monitoring Guidance</h4>'
                f'<div style="white-space:pre-wrap;">{response}</div></div>',
                unsafe_allow_html=True,
            )


def page_symptom_checker():
    page_header("🔍 Symptom Checker", "Rule-based symptom mapping to possible diseases.")
    disclaimer_banner()

    animal_type = st.selectbox("Animal Type", ["Cattle", "Poultry", "Goat"], key="symptom_animal")
    symptoms = st.multiselect("Select observed symptoms", SYMPTOM_OPTIONS)

    if symptoms:
        possible = map_symptoms_to_diseases(animal_type, symptoms)
        if possible:
            st.subheader("Possible Diseases")
            cols = st.columns(min(len(possible), 3))
            for i, disease in enumerate(possible):
                with cols[i % len(cols)]:
                    st.markdown(
                        f'<div class="disease-kb-card"><h4>{disease}</h4>'
                        f"<p>Based on selected symptoms for {animal_type}.</p>"
                        f"<p>Consult a veterinarian for confirmation.</p></div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No specific disease mapping for selected symptoms. Consult a vet if concerned.")

        if st.button("🤖 Ask AI for Symptom Guidance"):
            with st.spinner("Consulting AI assistant..."):
                response = get_ai_guidance(
                    animal_type,
                    "Symptom-based screening",
                    user_notes=f"Symptoms: {', '.join(symptoms)}",
                    context_type="symptoms",
                )
            st.markdown(
                f'<div class="ai-guidance-card"><h4>🤖 AI Symptom Guidance</h4>'
                f'<div style="white-space:pre-wrap;">{response}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Select one or more symptoms to see possible disease matches.")


def page_knowledge_base():
    page_header("📚 Disease Knowledge Base", "Educational disease reference cards.")
    disclaimer_banner()

    f1, f2 = st.columns(2)
    with f1:
        animal_filter = st.selectbox("Animal type filter", ["All", "Cattle", "Poultry", "Goat"])
    with f2:
        risk_filter = st.selectbox("Risk filter", ["All", "Low", "Medium", "High"])

    filtered = KNOWLEDGE_BASE
    if animal_filter != "All":
        filtered = [d for d in filtered if d["animal"] == animal_filter or d["animal"] == "All"]
    if risk_filter != "All":
        filtered = [d for d in filtered if d["risk"] == risk_filter]

    cols = st.columns(3)
    for i, disease in enumerate(filtered):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="disease-kb-card">
                    <h4>{disease['name']}</h4>
                    <p><strong>Animal:</strong> {disease['animal']}</p>
                    <p>{risk_badge_html(disease['risk'])}</p>
                    <p><strong>Common signs:</strong> {disease['signs']}</p>
                    <p><strong>Recommendation:</strong> {disease['advice']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_ai_vet():
    page_header("🤖 AI Vet Assistant", "Ask questions about livestock health and care.")
    disclaimer_banner()

    animal_type = st.selectbox("Animal type", ["Cattle", "Poultry", "Goat", "Other"])
    disease_options = [
        "Unknown",
        "Healthy",
        "Foot and Mouth Disease",
        "IBK",
        "Lumpy Skin Disease",
        "Coccidiosis",
        "Newcastle Disease",
        "Salmonella",
        "Abscess / Swelling",
        "Mastitis",
        "Pink Eye",
        "Sore Mouth / ORF",
    ]
    disease = st.selectbox("Possible disease", disease_options)
    question = st.text_area(
        "Describe symptoms, behavior changes, or your question",
        height=120,
    )

    if st.button("🤖 Ask AI Assistant", type="primary"):
        if not question.strip():
            st.warning("Please describe your question or symptoms.")
        else:
            with st.spinner("AI assistant is thinking..."):
                response = get_ai_guidance(
                    animal_type,
                    disease,
                    user_notes=question,
                    context_type="manual",
                )
            st.markdown(
                f'<div class="ai-guidance-card"><h4>🤖 AI Assistant Response</h4>'
                f'<div style="white-space:pre-wrap;">{response}</div></div>',
                unsafe_allow_html=True,
            )


def page_model_performance():
    page_header("📊 Model Performance", "Analytics and class-wise metrics for each AI model.")
    disclaimer_banner()

    st.markdown(
        "<p><strong>Interpretation:</strong> Poultry model is strongest. Cattle model is strong. "
        "Goat model is prototype-level due to limited dataset.</p>",
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    for i, (name, perf) in enumerate(MODEL_PERFORMANCE.items()):
        with cols[i]:
            acc = perf["overall_accuracy"]
            if acc >= 90:
                badge = '<span class="badge-excellent">Excellent</span>'
            elif acc >= 80:
                badge = '<span class="badge-strong">Strong</span>'
            elif acc >= 70:
                badge = '<span class="badge-medium">Moderate</span>'
            else:
                badge = '<span class="badge-prototype">Prototype / Needs Improvement</span>'

            note = ""
            if name == "Goat":
                note = "<p><em>Prototype visual screening model</em></p>"

            st.markdown(
                f"""
                <div class="model-card">
                    <h3>{MODEL_SUMMARY[name]['icon']} {name}</h3>
                    <div class="acc">{acc}%</div>
                    <p>Overall test accuracy</p>
                    {badge}
                    <p>{perf['num_classes']} classes · {perf['status']}</p>
                    {note}
                </div>
                """,
                unsafe_allow_html=True,
            )

    for name, perf in MODEL_PERFORMANCE.items():
        st.subheader(f"{name} Model — Class-wise Performance")
        if name == "Goat" and "validation_accuracy" in perf:
            st.caption(f"Validation accuracy: {perf['validation_accuracy']}%")
        df = pd.DataFrame(perf["classes"])
        df.columns = ["Class", "Precision", "Recall", "F1-Score"]
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("**F1-Score visualization**")
        for row in perf["classes"]:
            f1_pct = int(row["f1"] * 100)
            st.progress(row["f1"], text=f"{row['class']}: F1 = {row['f1']:.2f}")


def page_prediction_history():
    page_header("📋 Prediction History", "Review past AI screening results.")
    disclaimer_banner()

    df = load_prediction_history()
    if df.empty or (len(df) == 1 and df.iloc[0].isna().all()):
        st.markdown(
            '<div class="metric-card" style="text-align:center;padding:2rem;">'
            "<p>No predictions yet. Upload or capture an image to start.</p></div>",
            unsafe_allow_html=True,
        )
    else:
        df = df.dropna(how="all")
        if df.empty:
            st.info("No predictions yet. Upload or capture an image to start.")
        else:
            f1, f2, f3 = st.columns(3)
            with f1:
                af = st.selectbox("Animal type", ["All"] + sorted(df["animal_type"].unique().tolist()))
            with f2:
                rf = st.selectbox("Risk", ["All"] + sorted(df["risk"].unique().tolist()))
            with f3:
                sf = st.selectbox("Source", ["All"] + sorted(df["source"].unique().tolist()))

            filtered = df.copy()
            if af != "All":
                filtered = filtered[filtered["animal_type"] == af]
            if rf != "All":
                filtered = filtered[filtered["risk"] == rf]
            if sf != "All":
                filtered = filtered[filtered["source"] == sf]

            st.dataframe(filtered, use_container_width=True, hide_index=True)

    if st.button("Clear History", type="secondary"):
        clear_prediction_history()
        st.success("Prediction history cleared.")
        st.rerun()


def page_about():
    page_header("ℹ️ About AgriGuard AI", "Project overview and technology stack.")
    disclaimer_banner()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="metric-card" style="margin-bottom: 1.5rem;">
                <h4 style="color: var(--primary); margin-top: 0; font-size: 1rem; font-weight: 700;">👥 DEVELOPERS</h4>
                <p style="margin: 0.35rem 0; font-size: 1.05rem;"><strong>Ahmad Hasan Tanseel</strong> <code style="color: var(--primary);">2024-CS-811</code></p>
                <p style="margin: 0.35rem 0; font-size: 1.05rem;"><strong>M Abdullah Noor</strong> <code style="color: var(--primary);">2024-CS-832</code></p>
                <p style="margin: 0.35rem 0; font-size: 1.05rem;"><strong>Huzaifa Rafi</strong> <code style="color: var(--primary);">2024-CS-839</code></p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            """
            <div class="metric-card" style="margin-bottom: 1.5rem; height: 100%;">
                <h4 style="color: var(--primary); margin-top: 0; font-size: 1rem; font-weight: 700;">🎓 SUPERVISOR</h4>
                <p style="margin: 0.35rem 0; font-size: 1.05rem;"><strong>Mr. Asim</strong></p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        **AgriGuard AI** is an AI-assisted livestock health surveillance prototype designed for
        exhibition and early-warning use.

        ### Supported Features
        - Image-based disease screening (cattle, poultry, goat)
        - Laptop camera capture and analysis
        - Species-specific PyTorch MobileNetV2 models
        - Confidence scores and risk levels
        - Disease information and recommendations
        - OpenAI-powered care guidance
        - Health routine tracking
        - Symptom checker
        - Prediction history logging
        - Model performance analytics

        ### Technology Stack
        - **PyTorch** — MobileNetV2 image classification
        - **Streamlit** — Interactive dashboard UI
        - **OpenAI API** — Educational care guidance (optional)

        ### Intended Use
        This application is intended for **exhibition**, **research demonstration**, and
        **early visual screening** only. It does not replace laboratory testing or professional diagnosis.
        """
    )

    st.markdown(
        """
        <div class="disclaimer-banner" style="margin-top:1.5rem;">
        <strong>Medical Disclaimer:</strong> This system is NOT a substitute for professional veterinary
        diagnosis, laboratory testing, or treatment. Always consult a qualified veterinary doctor
        for serious symptoms, sudden illness, or herd outbreaks.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if "show_settings" not in st.session_state:
        st.session_state["show_settings"] = False
    if "theme_is_dark" not in st.session_state:
        st.session_state["theme_is_dark"] = True
    if "navigation" not in st.session_state:
        st.session_state["navigation"] = "Dashboard"

    with st.sidebar:
        st.markdown("## 🌿 AgriGuard AI")
        st.markdown("---")

        page = st.radio("Navigation", PAGES, key="navigation", label_visibility="collapsed")
        st.markdown("---")

        # Settings button at the bottom of the sidebar
        if st.button("⚙️ Settings", key="sidebar_settings_btn", use_container_width=True):
            st.session_state["show_settings"] = not st.session_state["show_settings"]

        if st.session_state["show_settings"]:
            theme_mode = st.selectbox(
                "UI Theme Mode 🎨",
                ["Dark Mode 🌙", "Light Mode ☀️"],
                index=0 if st.session_state["theme_is_dark"] else 1,
                key="temp_theme_select"
            )
            st.session_state["theme_is_dark"] = "Dark" in theme_mode
            st.markdown("---")

        is_dark = st.session_state["theme_is_dark"]
        
    inject_custom_css(is_dark)

    page_map = {
        "Dashboard": page_dashboard,
        "Upload Diagnosis": page_upload_diagnosis,
        "Live Camera / Surveillance": page_live_camera,
        "Health Routine Tracker": page_health_routine,
        "Symptom Checker": page_symptom_checker,
        "Disease Knowledge Base": page_knowledge_base,
        "AI Vet Assistant": page_ai_vet,
        "Model Performance": page_model_performance,
        "Prediction History": page_prediction_history,
        "About": page_about,
    }

    page_map[page]()
    render_footer()


if __name__ == "__main__":
    main()
