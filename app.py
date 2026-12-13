import json
import os
import time
import textwrap
import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import streamlit as st
import streamlit.components.v1 as components
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf

from preprocessing import (
    INK_THRESHOLD,
    crop_to_ink,
    preprocess_emnist,
    preprocess_mnist,
    preprocess_urdu,
    to_ink_array,
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="MHCRS | Multilingual Character Recognition",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

PREPROCESS_FN_MAP = {
    "preprocess_mnist": preprocess_mnist,
    "preprocess_emnist": preprocess_emnist,
    "preprocess_urdu": preprocess_urdu,
}

ENGLISH_LABELS = [chr(ord("A") + i) for i in range(26)]

URDU_FOLDER_LABELS = [
    "alif", "alif mad aa", "ayn", "baa", "bari yaa", "cheey", "choti yaa",
    "daal", "dhaal", "faa", "gaaf", "ghain", "haa1", "haa2", "haa3",
    "hamza", "jeem", "kaaf", "khaa", "laam", "meem", "noon", "noonghunna",
    "paa", "qaaf", "raa", "rhraa", "seen", "seey", "sheen", "swaad",
    "taa", "ttaa", "twa", "waw", "zaaa", "zaal", "zhaa", "zwaa", "zwaad"
]

URDU_SCRIPT_MAP = {
    "alif": "ا", "alif mad aa": "آ", "ayn": "ع", "baa": "ب", "bari yaa": "ے",
    "cheey": "چ", "choti yaa": "ی", "daal": "د", "dhaal": "ڈ", "faa": "ف",
    "gaaf": "گ", "ghain": "غ", "haa1": "ح", "haa2": "ہ", "haa3": "ھ",
    "hamza": "ء", "jeem": "ج", "kaaf": "ک", "khaa": "خ", "laam": "ل",
    "meem": "م", "noon": "ن", "noonghunna": "ں", "paa": "پ", "qaaf": "ق",
    "raa": "ر", "rhraa": "ڑ", "seen": "س", "seey": "ث", "sheen": "ش",
    "swaad": "ص", "taa": "ت", "ttaa": "ٹ", "twa": "ط", "waw": "و",
    "zaaa": "ز", "zaal": "ذ", "zhaa": "ژ", "zwaa": "ظ", "zwaad": "ض"
}

MODE_CONFIG = {
    "Digits (0-9)": {
        "subtitle": "MNIST",
        "model_file": "mnist_model.keras",
        "meta_file": "mnist_model_meta.json",
        "preprocess_fn": "preprocess_mnist",
        "img_size": 28,
        "params_text": "468,394",
        "epochs_text": "18",
        "labels": [str(i) for i in range(10)],
        "dataset_text": "MNIST Digits (0-9)",
        "split_text": "60,000 train / 10,000 test images",
        "accuracy_text": "99.41%",
        "macro_f1_text": "0.9941",
        "classes_count": "10 Classes",
        "arch_text": "CNN -> Dense -> Softmax(10) | 28x28",
        "prompt_text": "Draw one isolated digit from 0 to 9 cleanly on the pad.",
        "is_urdu": False,
    },
    "English (A-Z)": {
        "subtitle": "EMNIST",
        "model_file": "emnist_letters_model.keras",
        "meta_file": "emnist_letters_model_meta.json",
        "preprocess_fn": "preprocess_emnist",
        "img_size": 28,
        "params_text": "589,626",
        "epochs_text": "23",
        "labels": ENGLISH_LABELS,
        "dataset_text": "EMNIST Letters (A-Z)",
        "split_text": "Stratified 76 / 9 / 15 train / val / test split across all 26 letters",
        "accuracy_text": "94.89%",
        "macro_f1_text": "0.9499",
        "classes_count": "26 Classes",
        "arch_text": "CNN -> Dropout -> Dense -> Softmax(26) | 28x28",
        "prompt_text": "Draw one isolated English letter (A-Z) on the pad.",
        "is_urdu": False,
    },
    "Urdu (40 Classes)": {
        "subtitle": "UHaT",
        "model_file": "urdu_characters_model.keras",
        "meta_file": "urdu_characters_model_meta.json",
        "preprocess_fn": "preprocess_urdu",
        "img_size": 48,
        "params_text": "1,477,960",
        "epochs_text": "27",
        "labels": URDU_FOLDER_LABELS,
        "dataset_text": "UHaT Urdu Characters (48x48)",
        "split_text": "40 isolated character classes (train / val / test split)",
        "accuracy_text": "98.56%",
        "macro_f1_text": "0.9857",
        "classes_count": "40 Classes",
        "arch_text": "CNN -> Dropout -> Dense -> Softmax(40) | 48x48",
        "prompt_text": "Draw one isolated Urdu character with clear nuqtay (dots).",
        "is_urdu": True,
    },
}


def format_label(label_name, is_urdu=False):
    if is_urdu:
        glyph = URDU_SCRIPT_MAP.get(label_name, "")
        return f"{glyph} ({label_name})" if glyph else label_name
    return str(label_name)


def resolve_artifact_path(filename):
    for candidate in [filename, os.path.join("models", filename)]:
        if os.path.exists(candidate):
            return candidate
    return None


def load_mode_metadata(cfg):
    labels = list(cfg["labels"])
    img_size = int(cfg["img_size"])
    fn_name = cfg["preprocess_fn"]
    meta_path = resolve_artifact_path(cfg["meta_file"])

    if meta_path:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta.get("classes"), list) and len(meta["classes"]) > 0:
                labels = [str(c) for c in meta["classes"]]
            if meta.get("img_size") is not None:
                img_size = int(meta["img_size"])
            elif meta.get("input_size") is not None:
                raw_in = str(meta["input_size"]).lower().split("x")[0]
                if raw_in.isdigit():
                    img_size = int(raw_in)
            for k in ("preprocess_fn", "preprocess_function", "preprocessor", "preprocess"):
                if isinstance(meta.get(k), str) and meta[k] in PREPROCESS_FN_MAP:
                    fn_name = meta[k]
                    break
        except Exception:
            pass

    return labels, img_size, fn_name, f"{len(labels)} Classes"


def certainty_tier(confidence_pct):
    if confidence_pct >= 85.0:
        return "HIGH CERTAINTY", "#34d399", "rgba(52, 211, 153, 0.14)"
    if confidence_pct >= 55.0:
        return "MODERATE MATCH", "#38bdf8", "rgba(56, 189, 248, 0.14)"
    return "AMBIGUOUS / OVERLAP", "#fbbf24", "rgba(251, 191, 36, 0.14)"


# ==========================================
# GLOBAL CSS & MOTION SYSTEM
# ==========================================
def inject_app_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    :root {
        --bg-base: #050811;
        --border-subtle: rgba(148, 163, 184, 0.14);
        --accent-cyan: #38bdf8;
        --accent-indigo: #818cf8;
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }

    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.025em;
    }

    .stApp {
        background-color: var(--bg-base);
        background-image:
            radial-gradient(ellipse 85% 50% at 50% -18%, rgba(56, 189, 248, 0.17), transparent),
            radial-gradient(circle at 88% 72%, rgba(99, 102, 241, 0.12), transparent 46%),
            linear-gradient(rgba(148, 163, 184, 0.028) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, 0.028) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
        background-attachment: fixed;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        padding-top: 1.15rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1360px !important;
    }

    section[data-testid="stSidebar"] {
        background: rgba(6, 9, 17, 0.97) !important;
        border-right: 1px solid var(--border-subtle);
    }

    @keyframes cardSlideUp {
        0% { opacity: 0; transform: translateY(14px) scale(0.985); }
        100% { opacity: 1; transform: translateY(0) scale(1); }
    }

    @keyframes topSweep {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(260%); }
    }

    @keyframes barGrow {
        0% { transform: scaleX(0); transform-origin: left; }
        100% { transform: scaleX(1); transform-origin: left; }
    }

    .panel-box {
        animation: cardSlideUp 0.42s cubic-bezier(0.16, 1, 0.3, 1) both;
        background: linear-gradient(155deg, rgba(22, 31, 52, 0.88), rgba(9, 14, 26, 0.96));
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        padding: 16px 18px;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        margin-bottom: 0.75rem;
    }

    .app-topbar {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1rem;
        padding: 0.95rem 1.4rem;
        margin-bottom: 1.25rem;
        background: linear-gradient(145deg, rgba(18, 26, 44, 0.9), rgba(9, 13, 24, 0.96));
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.07);
    }

    .app-topbar::after {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 42%;
        height: 2px;
        background: linear-gradient(90deg, transparent, #38bdf8, #818cf8, transparent);
        animation: topSweep 4.2s ease-in-out infinite;
        pointer-events: none;
    }

    .brand-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.42rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff 0%, #bae6fd 55%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }

    div[data-testid="stRadio"] > div {
        background: rgba(9, 13, 23, 0.94);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }

    div[data-testid="stRadio"] label {
        border-radius: 9px !important;
        padding: 6px 12px !important;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #38bdf8 0%, #6366f1 100%);
        color: #ffffff !important;
        border: none;
        border-radius: 12px;
        padding: 0.78rem 1.4rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        box-shadow: 0 10px 28px rgba(56, 189, 248, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.25);
        transition: all 0.24s cubic-bezier(0.16, 1, 0.3, 1);
    }

    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 34px rgba(99, 102, 241, 0.46);
    }

    div.stButton > button[kind="primary"] p {
        color: #ffffff !important;
    }

    div.stButton > button[kind="secondary"],
    div[data-testid="stPopover"] > button {
        background: rgba(255, 255, 255, 0.03) !important;
        color: #e2e8f0 !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 11px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }

    div.stButton > button[kind="secondary"]:hover,
    div[data-testid="stPopover"] > button:hover {
        border-color: rgba(56, 189, 248, 0.42) !important;
        background: rgba(56, 189, 248, 0.08) !important;
    }

    .canvas-stage {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 10px;
        border-radius: 18px;
        background: radial-gradient(circle at center, rgba(56, 189, 248, 0.09) 0%, rgba(4, 6, 12, 0.98) 76%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        box-shadow: inset 0 0 32px rgba(0, 0, 0, 0.9), 0 14px 32px rgba(0, 0, 0, 0.5), 0 0 24px rgba(56, 189, 248, 0.09);
    }

    .dev-badge {
        padding: 10px 13px;
        border-radius: 12px;
        background: rgba(56, 189, 248, 0.08);
        border: 1px solid rgba(56, 189, 248, 0.24);
        margin-bottom: 1rem;
    }

    .anim-fill {
        animation: barGrow 0.68s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    .history-strip {
        display: flex;
        gap: 10px;
        overflow-x: auto;
        padding-bottom: 6px;
    }

    .history-pill {
        min-width: 156px;
        background: rgba(15, 22, 38, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 10px 12px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
        transition: transform 0.2s ease, border-color 0.2s ease;
        flex-shrink: 0;
    }

    .history-pill:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.38);
    }

    .history-pill.latest {
        border-color: rgba(56, 189, 248, 0.52);
        background: linear-gradient(150deg, rgba(22, 35, 60, 0.96), rgba(12, 18, 32, 0.98));
    }

    ::-webkit-scrollbar {
        width: 7px;
        height: 7px;
    }
    ::-webkit-scrollbar-track {
        background: #050811;
    }
    ::-webkit-scrollbar-thumb {
        background: #1e293b;
        border-radius: 4px;
    }


    /* ===== MHCRS PROFESSIONAL FRONTEND REFINEMENT ===== */
    .block-container { max-width: 1480px !important; padding-top: 1.35rem !important; }
    .stApp { background-color: #050811; }
    section[data-testid="stSidebar"] > div { padding-top: 1.25rem; }
    .app-topbar { padding: 1.35rem 1.65rem; border-radius: 20px; margin-bottom: 1.45rem; }
    .brand-title { font-size: clamp(1.25rem, 2.2vw, 1.85rem); line-height: 1.25; }
    .panel-box { border-radius: 18px; padding: 18px 20px; }
    div[data-testid="stRadio"] > div { flex-wrap: wrap; }
    div[data-testid="stRadio"] label p { font-weight: 600 !important; }
    div[data-testid="stFileUploader"] section {
        background: linear-gradient(145deg, rgba(10, 16, 29, .94), rgba(13, 22, 39, .88));
        border: 1px dashed rgba(56,189,248,.48);
        border-radius: 14px;
        transition: border-color .25s ease, background .25s ease, box-shadow .25s ease;
    }
    div[data-testid="stFileUploader"] section:hover {
        border-color: rgba(56,189,248,.82);
        background: rgba(16, 28, 48, .96);
        box-shadow: 0 0 24px rgba(56,189,248,.09);
    }
    /* Uploaded image preview is a real Streamlit container, not a decorative HTML wrapper. */
    .st-key-uploaded-preview {
        position: relative;
        overflow: hidden;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 270px;
        padding: 14px 16px 10px;
        margin-top: 10px;
        border: 1px solid rgba(56,189,248,.38);
        border-radius: 17px;
        background:
            radial-gradient(ellipse at 50% 42%, rgba(56,189,248,.12), transparent 66%),
            linear-gradient(145deg, rgba(8,14,26,.98), rgba(5,9,18,.98));
        box-shadow: inset 0 0 34px rgba(0,0,0,.42), 0 12px 30px rgba(0,0,0,.25);
        animation: cardSlideUp .38s ease both;
    }
    .st-key-uploaded-preview::before {
        content: "INPUT IMAGE • READY FOR PREPROCESSING";
        display: block;
        width: 100%;
        padding: 0 0 9px;
        margin-bottom: 8px;
        color: #7dd3fc;
        font: 700 .62rem 'JetBrains Mono', monospace;
        letter-spacing: .12em;
        text-align: left;
        border-bottom: 1px solid rgba(56,189,248,.16);
    }
    .st-key-uploaded-preview [data-testid="stImage"] {
        display: flex;
        justify-content: center;
        width: 100%;
    }
    .st-key-uploaded-preview img {
        max-height: 225px;
        width: auto !important;
        max-width: 100%;
        object-fit: contain;
        border-radius: 9px;
        filter: drop-shadow(0 8px 20px rgba(56,189,248,.12));
        animation: previewReveal .48s cubic-bezier(.16,1,.3,1) both;
    }
    @keyframes previewReveal {
        from { opacity: 0; transform: translateY(8px) scale(.97); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes scanLine {
        0% { transform: translateY(-120%); opacity: 0; }
        12% { opacity: .7; }
        88% { opacity: .7; }
        100% { transform: translateY(290px); opacity: 0; }
    }
    .st-key-uploaded-preview::after {
        content: "";
        position: absolute;
        left: 0;
        right: 0;
        top: 42px;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(56,189,248,.55), transparent);
        box-shadow: 0 0 14px rgba(56,189,248,.32);
        pointer-events: none;
        animation: scanLine 5.5s ease-in-out infinite;
    }
    .recognition-insight-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 9px;
        margin: 12px 0 10px;
    }
    .recognition-insight {
        padding: 11px 12px;
        border-radius: 13px;
        border: 1px solid rgba(148,163,184,.14);
        background: linear-gradient(145deg, rgba(18,29,49,.9), rgba(9,14,26,.94));
        animation: cardSlideUp .45s ease both;
    }
    .recognition-insight .k {
        color: #7dd3fc;
        font: 700 .59rem 'JetBrains Mono', monospace;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    .recognition-insight .v {
        color: #f8fafc;
        font: 800 1.15rem 'Plus Jakarta Sans', sans-serif;
        margin-top: 5px;
    }
    .recognition-insight .s { color: #94a3b8; font-size: .68rem; margin-top: 2px; }
    div[data-testid="stSlider"] [data-baseweb="slider"] { padding-top: .5rem; }
    div[data-testid="stSelectbox"] > div, div[data-testid="stNumberInput"] > div { background: rgba(10,16,29,.8); }
    div[data-testid="stAlert"] { border-radius: 12px; }
    div[data-testid="stPopover"] > button { min-height: 42px; }
    .canvas-stage iframe { border-radius: 12px; }
    .history-strip { scrollbar-width: thin; }

    /* Signature handwriting + live ink workspace motion */
    .signature-writing {
        width: min(230px, 26vw);
        height: 62px;
        margin-left: auto;
        flex: 0 0 auto;
        opacity: .96;
        filter: drop-shadow(0 0 10px rgba(56,189,248,.20));
    }
    .signature-writing path {
        fill: none;
        stroke: #7dd3fc;
        stroke-width: 2.4;
        stroke-linecap: round;
        stroke-linejoin: round;
        stroke-dasharray: 420;
        stroke-dashoffset: 420;
        animation: writeInk 4.8s cubic-bezier(.62,0,.32,1) infinite;
    }
    .signature-writing path:nth-child(2) { animation-delay: .55s; stroke: #a5b4fc; }
    .signature-writing path:nth-child(3) { animation-delay: 1.05s; stroke: #bae6fd; }
    @keyframes writeInk {
        0% { stroke-dashoffset: 420; opacity: .35; }
        42%, 72% { stroke-dashoffset: 0; opacity: 1; }
        92%, 100% { stroke-dashoffset: -420; opacity: .25; }
    }
    .canvas-stage {
        position: relative;
        overflow: hidden;
        isolation: isolate;
    }
    .canvas-stage::after {
        content: "";
        position: absolute;
        z-index: 5;
        pointer-events: none;
        left: 8%; right: 8%; top: 10%; height: 2px;
        background: linear-gradient(90deg, transparent, rgba(56,189,248,.58), transparent);
        box-shadow: 0 0 15px rgba(56,189,248,.38);
        opacity: .45;
        animation: canvasScan 6.5s ease-in-out infinite;
    }
    @keyframes canvasScan {
        0%, 100% { transform: translateY(0); opacity: .08; }
        50% { transform: translateY(245px); opacity: .62; }
    }
    .workspace-kicker {
        display: inline-flex; align-items: center; gap: 8px;
        font-family: 'JetBrains Mono', monospace; font-size: .66rem;
        letter-spacing: .14em; color: #7dd3fc;
    }
    .workspace-kicker::before {
        content: ""; width: 7px; height: 7px; border-radius: 50%;
        background: #34d399; box-shadow: 0 0 10px rgba(52,211,153,.8);
        animation: statusPulse 1.8s ease-in-out infinite;
    }
    @keyframes statusPulse { 0%,100% { opacity:.45; transform:scale(.8); } 50% { opacity:1; transform:scale(1.15); } }
    @media (max-width: 900px) {
        .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
        .app-topbar { padding: 1.1rem; }
        .signature-writing { width: 150px; height: 48px; }
        .recognition-insight-grid { grid-template-columns: 1fr; }
        .st-key-uploaded-preview { min-height: 220px; }
        .st-key-uploaded-preview img { max-height: 185px; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; }
    }

    </style>
    """, unsafe_allow_html=True)


# ==========================================
# MERGED HIGH-CRAFT ANIMATED OUTPUT STAGE
# ==========================================
def render_merged_output_hero(res):
    clamped = max(0.0, min(100.0, float(res["confidence"])))
    radius = 52
    circumference = 2 * np.pi * radius
    dash_offset = circumference * (1.0 - clamped / 100.0)

    hero_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@700;800&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            font-family: 'Inter', sans-serif;
            color: #f8fafc;
            overflow: hidden;
        }}
        .hero-card {{
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            background: radial-gradient(circle at 82% 35%, rgba(56, 189, 248, 0.16), rgba(13, 19, 34, 0.96) 65%),
                        linear-gradient(145deg, rgba(22, 32, 54, 0.96), rgba(9, 14, 26, 0.99));
            border: 1px solid rgba(56, 189, 248, 0.36);
            padding: 22px 26px;
            box-shadow: 0 20px 44px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
            animation: cardEntrance 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
        }}
        @keyframes cardEntrance {{
            0% {{ opacity: 0; transform: translateY(14px) scale(0.985); }}
            100% {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}
        .grid-bg {{
            position: absolute;
            inset: 0;
            background-image: radial-gradient(rgba(56, 189, 248, 0.14) 1px, transparent 1px);
            background-size: 20px 20px;
            mask-image: radial-gradient(circle at 80% 45%, black 15%, transparent 72%);
            -webkit-mask-image: radial-gradient(circle at 80% 45%, black 15%, transparent 72%);
            pointer-events: none;
        }}
        .laser-sweep {{
            position: absolute;
            top: 0;
            left: -40%;
            width: 38%;
            height: 2px;
            background: linear-gradient(90deg, transparent, #38bdf8, #818cf8, transparent);
            animation: sweepLine 3.6s ease-in-out infinite;
            pointer-events: none;
        }}
        @keyframes sweepLine {{
            0% {{ left: -40%; }}
            100% {{ left: 115%; }}
        }}
        .hero-layout {{
            position: relative;
            z-index: 2;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 20px;
        }}
        .left-info {{
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-width: 0;
            flex: 1;
        }}
        .top-meta {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 10px;
        }}
        .script-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #38bdf8;
        }}
        .tier-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {res["tier_color"]};
            background: {res["tier_bg"]};
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 3px 9px;
            border-radius: 999px;
        }}
        .glyph-reveal {{
            font-family: 'Instrument Serif', 'Plus Jakarta Sans', Georgia, serif;
            font-size: 4.15rem;
            font-weight: 400;
            line-height: 1.06;
            background: linear-gradient(135deg, #ffffff 15%, #bae6fd 70%, #a5b4fc 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 2px 0 12px 0;
            animation: glyphPop 0.62s cubic-bezier(0.16, 1, 0.3, 1) both;
        }}
        @keyframes glyphPop {{
            0% {{ opacity: 0; transform: translateY(10px) scale(0.94); filter: blur(4px); }}
            100% {{ opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }}
        }}
        .runner-row {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
            padding-top: 10px;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: #94a3b8;
        }}
        .runner-row b {{
            color: #e2e8f0;
        }}
        .gap-badge {{
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.24);
            padding: 2px 8px;
            border-radius: 6px;
            font-size: 11px;
        }}
        .right-gauge {{
            position: relative;
            width: 152px;
            height: 152px;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .orbit-ring {{
            position: absolute;
            inset: 0;
            border-radius: 50%;
            border: 1px dashed rgba(56, 189, 248, 0.35);
            animation: spinSlow 14s linear infinite;
        }}
        .orbit-ring::after {{
            content: "";
            position: absolute;
            top: -3px;
            left: 50%;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #38bdf8;
            box-shadow: 0 0 10px #38bdf8;
        }}
        @keyframes spinSlow {{
            100% {{ transform: rotate(360deg); }}
        }}
        .ring-svg {{
            width: 128px;
            height: 128px;
            transform: rotate(-90deg);
            filter: drop-shadow(0 0 14px rgba(56, 189, 248, 0.26));
        }}
        .ring-track {{
            fill: none;
            stroke: rgba(148, 163, 184, 0.14);
            stroke-width: 8.5;
        }}
        .ring-fill {{
            fill: none;
            stroke: url(#mergedGrad);
            stroke-width: 8.5;
            stroke-linecap: round;
            stroke-dasharray: {circumference:.2f};
            stroke-dashoffset: {dash_offset:.2f};
            animation: arcDraw 0.95s cubic-bezier(0.16, 1, 0.3, 1) both;
        }}
        @keyframes arcDraw {{
            0% {{ stroke-dashoffset: {circumference:.2f}; }}
            100% {{ stroke-dashoffset: {dash_offset:.2f}; }}
        }}
        .gauge-center {{
            position: absolute;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
        }}
        .pct-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 21px;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }}
        .pct-lbl {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 9.5px;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #7dd3fc;
            margin-top: 3px;
        }}
    </style>
    </head>
    <body>
        <div class="hero-card">
            <div class="grid-bg"></div>
            <div class="laser-sweep"></div>
            <div class="hero-layout">
                <div class="left-info">
                    <div class="top-meta">
                        <span class="script-tag">Recognized Output • {res["subtitle"]}</span>
                        <span class="tier-pill">{res["tier_text"]}</span>
                    </div>
                    <div class="glyph-reveal">{res["pred_display"]}</div>
                    <div class="runner-row">
                        <span>Runner-up: <b>{res["second_display"]}</b> ({res["second_conf"]:.1f}%)</span>
                        <span class="gap-badge">+{res["margin"]:.1f}% margin</span>
                    </div>
                </div>
                <div class="right-gauge">
                    <div class="orbit-ring"></div>
                    <svg class="ring-svg" viewBox="0 0 128 128">
                        <defs>
                            <linearGradient id="mergedGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                                <stop offset="0%" stop-color="#38bdf8"/>
                                <stop offset="100%" stop-color="#818cf8"/>
                            </linearGradient>
                        </defs>
                        <circle class="ring-track" cx="64" cy="64" r="{radius}"/>
                        <circle class="ring-fill" cx="64" cy="64" r="{radius}"/>
                    </svg>
                    <div class="gauge-center">
                        <div class="pct-val">{clamped:.1f}%</div>
                        <div class="pct-lbl">Confidence</div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    components.html(hero_html, height=212)


# ==========================================
# ANIMATED STANDBY WITH SERIF SPECIMEN FONTS
# ==========================================
def render_animated_standby(mode_name, cfg, img_size, classes_text):
    standby_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #f8fafc;
            overflow: hidden;
        }}
        .hud-container {{
            height: 455px;
            border-radius: 20px;
            background: radial-gradient(circle at 50% 42%, rgba(56, 189, 248, 0.12), rgba(11, 16, 28, 0.93) 72%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            position: relative;
            padding: 24px;
            text-align: center;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
        }}
        .grid-overlay {{
            position: absolute;
            inset: 0;
            background-image: radial-gradient(rgba(56, 189, 248, 0.16) 1px, transparent 1px);
            background-size: 22px 22px;
            mask-image: radial-gradient(circle at center, black 35%, transparent 78%);
            -webkit-mask-image: radial-gradient(circle at center, black 35%, transparent 78%);
            pointer-events: none;
        }}
        .radar-wrap {{
            position: relative;
            width: 148px;
            height: 148px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 18px;
        }}
        .ring-outer {{
            position: absolute;
            inset: 0;
            border-radius: 50%;
            border: 1.5px dashed rgba(56, 189, 248, 0.5);
            animation: spinSlow 13s linear infinite;
        }}
        .ring-mid {{
            position: absolute;
            inset: 16px;
            border-radius: 50%;
            border: 2.5px solid transparent;
            border-top-color: #38bdf8;
            border-right-color: #818cf8;
            animation: spinReverse 3.8s linear infinite;
        }}
        .ring-core {{
            width: 82px;
            height: 82px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.22), rgba(15, 23, 42, 0.96));
            border: 1px solid rgba(56, 189, 248, 0.42);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 30px rgba(56, 189, 248, 0.28);
            animation: coreBreathe 2.5s ease-in-out infinite;
        }}
        .glyph-cycle {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 2.55rem;
            font-weight: 400;
            line-height: 1;
            color: #f8fafc;
            text-shadow: 0 0 18px rgba(56, 189, 248, 0.65);
            transition: opacity 0.22s ease, transform 0.22s ease;
        }}
        .scan-line {{
            position: absolute;
            width: 112px;
            height: 2px;
            background: linear-gradient(90deg, transparent, #38bdf8, transparent);
            box-shadow: 0 0 14px #38bdf8;
            animation: scanMove 2.3s ease-in-out infinite;
        }}
        @keyframes spinSlow {{ 100% {{ transform: rotate(360deg); }} }}
        @keyframes spinReverse {{ 100% {{ transform: rotate(-360deg); }} }}
        @keyframes coreBreathe {{
            0%, 100% {{ transform: scale(1); }}
            50% {{ transform: scale(1.07); }}
        }}
        @keyframes scanMove {{
            0%, 100% {{ transform: translateY(-27px); opacity: 0.25; }}
            50% {{ transform: translateY(27px); opacity: 0.98; }}
        }}
        .hud-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.11);
            border: 1px solid rgba(56, 189, 248, 0.28);
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }}
        .hud-title {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 26px;
            font-weight: 400;
            letter-spacing: -0.01em;
            color: #f8fafc;
            margin-bottom: 6px;
        }}
        .hud-desc {{
            font-family: 'Inter', sans-serif;
            font-size: 13.5px;
            color: #94a3b8;
            max-width: 365px;
            line-height: 1.5;
            margin-bottom: 14px;
        }}
        .wave-bars {{
            display: flex;
            align-items: flex-end;
            gap: 4px;
            height: 22px;
            margin-bottom: 14px;
        }}
        .wave-bar {{
            width: 4px;
            border-radius: 99px;
            background: linear-gradient(180deg, #38bdf8, #818cf8);
            animation: wavePulse 1.2s ease-in-out infinite;
        }}
        @keyframes wavePulse {{
            0%, 100% {{ height: 6px; opacity: 0.45; }}
            50% {{ height: 22px; opacity: 1; }}
        }}
        .telemetry-row {{
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            justify-content: center;
        }}
        .tele-chip {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #cbd5e1;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(148, 163, 184, 0.15);
            padding: 5px 10px;
            border-radius: 8px;
        }}
    </style>
    </head>
    <body>
        <div class="hud-container">
            <div class="grid-overlay"></div>
            <div class="radar-wrap">
                <div class="ring-outer"></div>
                <div class="ring-mid"></div>
                <div class="ring-core">
                    <span id="glyphDisplay" class="glyph-cycle">7</span>
                </div>
                <div class="scan-line"></div>
            </div>
            <div class="hud-badge">Neural Engine Armed • {cfg["subtitle"]}</div>
            <div class="hud-title">Awaiting Character Input</div>
            <div class="hud-desc">{cfg["prompt_text"]}</div>
            <div class="wave-bars">
                <div class="wave-bar" style="animation-delay: 0.0s;"></div>
                <div class="wave-bar" style="animation-delay: 0.15s;"></div>
                <div class="wave-bar" style="animation-delay: 0.3s;"></div>
                <div class="wave-bar" style="animation-delay: 0.45s;"></div>
                <div class="wave-bar" style="animation-delay: 0.6s;"></div>
                <div class="wave-bar" style="animation-delay: 0.75s;"></div>
                <div class="wave-bar" style="animation-delay: 0.9s;"></div>
            </div>
            <div class="telemetry-row">
                <div class="tele-chip">Mode: {mode_name}</div>
                <div class="tele-chip">{classes_text}</div>
                <div class="tele-chip">Test: {cfg["accuracy_text"]}</div>
                <div class="tele-chip">{img_size}x{img_size}x1</div>
            </div>
        </div>
        <script>
            const glyphs = ["7", "A", "ب", "3", "R", "ش", "9", "K", "ع", "م"];
            let idx = 0;
            const el = document.getElementById("glyphDisplay");
            setInterval(() => {{
                el.style.opacity = "0";
                el.style.transform = "scale(0.84)";
                setTimeout(() => {{
                    idx = (idx + 1) % glyphs.length;
                    el.textContent = glyphs[idx];
                    el.style.opacity = "1";
                    el.style.transform = "scale(1)";
                }}, 200);
            }}, 1500);
        </script>
    </body>
    </html>
    """
    components.html(standby_html, height=465)


# ==========================================
# REJECTION CARD (SHOWN IN THE OUTPUT PANEL)
# ==========================================
def render_rejection_card(rej, cfg):
    tips_by_kind = {
        "multi": [
            "Press <b>Clear Pad</b> to erase the drawing",
            "Draw only <b>one</b> character at a time",
            "Keep the dots (nuqtay) close to their character",
        ],
        "unsure": [
            "Draw the character <b>larger</b> and centered",
            "Use a clean, continuous stroke",
            "Check that the selected model matches the script",
        ],
    }
    tips_html = "".join(f'<li>{t}</li>' for t in tips_by_kind.get(rej["kind"], []))
    chips_html = "".join(f'<div class="chip">{c}</div>' for c in rej["chips"])

    reject_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #f8fafc;
            overflow: hidden;
        }}
        .card {{
            position: relative;
            height: 455px;
            border-radius: 20px;
            background: radial-gradient(circle at 50% 36%, rgba(251, 113, 133, 0.13), rgba(11, 16, 28, 0.94) 72%);
            border: 1px solid rgba(251, 113, 133, 0.34);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 24px;
            text-align: center;
            overflow: hidden;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 0 28px rgba(251, 113, 133, 0.07);
            animation: enter 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
        }}
        @keyframes enter {{
            0% {{ opacity: 0; transform: translateY(12px) scale(0.985); }}
            100% {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}
        .grid {{
            position: absolute;
            inset: 0;
            background-image: radial-gradient(rgba(251, 113, 133, 0.15) 1px, transparent 1px);
            background-size: 22px 22px;
            mask-image: radial-gradient(circle at center, black 30%, transparent 76%);
            -webkit-mask-image: radial-gradient(circle at center, black 30%, transparent 76%);
            pointer-events: none;
        }}
        .sweep {{
            position: absolute;
            top: 0;
            left: -40%;
            width: 38%;
            height: 2px;
            background: linear-gradient(90deg, transparent, #fb7185, #fbbf24, transparent);
            animation: sweep 3.4s ease-in-out infinite;
        }}
        @keyframes sweep {{ 0% {{ left: -40%; }} 100% {{ left: 115%; }} }}
        .icon-wrap {{
            position: relative;
            width: 112px;
            height: 112px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 18px;
        }}
        .ring {{
            position: absolute;
            inset: 0;
            border-radius: 50%;
            border: 1.5px dashed rgba(251, 113, 133, 0.5);
            animation: spin 14s linear infinite;
        }}
        .pulse {{
            position: absolute;
            inset: 10px;
            border-radius: 50%;
            border: 2px solid rgba(251, 113, 133, 0.55);
            animation: pulse 2s ease-out infinite;
        }}
        @keyframes spin {{ 100% {{ transform: rotate(360deg); }} }}
        @keyframes pulse {{
            0% {{ transform: scale(0.86); opacity: 0.9; }}
            100% {{ transform: scale(1.18); opacity: 0; }}
        }}
        .core {{
            position: relative;
            width: 68px;
            height: 68px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(251, 113, 133, 0.28), rgba(15, 23, 42, 0.96));
            border: 1px solid rgba(251, 113, 133, 0.5);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 26px rgba(251, 113, 133, 0.28);
            animation: shake 0.5s ease-in-out 0.25s 1;
        }}
        @keyframes shake {{
            0%, 100% {{ transform: translateX(0); }}
            20% {{ transform: translateX(-5px); }}
            40% {{ transform: translateX(5px); }}
            60% {{ transform: translateX(-3px); }}
            80% {{ transform: translateX(3px); }}
        }}
        .badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #fda4af;
            background: rgba(251, 113, 133, 0.11);
            border: 1px solid rgba(251, 113, 133, 0.3);
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }}
        .title {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 28px;
            font-weight: 400;
            letter-spacing: -0.01em;
            color: #f8fafc;
            margin-bottom: 6px;
        }}
        .desc {{
            font-size: 13.5px;
            color: #94a3b8;
            max-width: 380px;
            line-height: 1.5;
            margin-bottom: 14px;
        }}
        .chips {{
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            justify-content: center;
            margin-bottom: 14px;
        }}
        .chip {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #fecdd3;
            background: rgba(251, 113, 133, 0.08);
            border: 1px solid rgba(251, 113, 133, 0.22);
            padding: 5px 10px;
            border-radius: 8px;
        }}
        .tips {{
            list-style: none;
            text-align: left;
            font-size: 12.5px;
            color: #cbd5e1;
            line-height: 1.7;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 10px 16px;
        }}
        .tips li::before {{
            content: "→";
            color: #fbbf24;
            margin-right: 8px;
        }}
        .tips b {{ color: #f8fafc; font-weight: 600; }}
    </style>
    </head>
    <body>
        <div class="card">
            <div class="grid"></div>
            <div class="sweep"></div>
            <div class="icon-wrap">
                <div class="ring"></div>
                <div class="pulse"></div>
                <div class="core">
                    <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#fda4af" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
                        <line x1="12" y1="9" x2="12" y2="13"></line>
                        <line x1="12" y1="17" x2="12.01" y2="17"></line>
                    </svg>
                </div>
            </div>
            <div class="badge">Input Rejected &bull; {cfg["subtitle"]}</div>
            <div class="title">{rej["headline"]}</div>
            <div class="desc">{rej["detail"]}</div>
            <div class="chips">{chips_html}</div>
            <ul class="tips">{tips_html}</ul>
        </div>
    </body>
    </html>
    """
    components.html(reject_html, height=465)


# ==========================================
# TOP-3 CANDIDATES + PROGRESSIVE DISCLOSURE BUTTONS
# ==========================================
def render_output_details(res):
    bars_html = ['<div class="panel-box" style="margin-top: 0.55rem;"><div style="font-size: 0.88rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.75rem;">Top-3 Candidate Matches</div>']
    for rank_i, cand in enumerate(res["top3"]):
        prob = cand["prob"]
        lbl_text = cand["label"]
        is_top = (rank_i == 0)
        bar_bg = "linear-gradient(90deg, #38bdf8, #818cf8)" if is_top else "rgba(148,163,184,0.28)"
        lbl_col = "#ffffff" if is_top else "#94a3b8"

        bars_html.append(textwrap.dedent(f"""
        <div style="margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: {lbl_col}; font-weight: 600; margin-bottom: 4px;">
                <span>#{rank_i + 1} {lbl_text}</span>
                <span style="font-family: 'JetBrains Mono', monospace;">{prob:.1f}%</span>
            </div>
            <div style="width: 100%; height: 6px; background: rgba(8, 12, 22, 0.95); border-radius: 99px; overflow: hidden;">
                <div class="anim-fill" style="width: {min(max(prob, 0.0), 100.0)}%; height: 100%; background: {bar_bg}; border-radius: 99px; animation-delay: {rank_i * 0.07:.2f}s;"></div>
            </div>
        </div>
        """))
    bars_html.append("</div>")
    st.markdown("".join(bars_html), unsafe_allow_html=True)

    # These indicators are derived from the actual inference result, not fabricated metrics.
    st.markdown(f"""
    <div class="recognition-insight-grid">
        <div class="recognition-insight">
            <div class="k">Confidence</div>
            <div class="v">{res["confidence"]:.1f}%</div>
            <div class="s">Top prediction probability</div>
        </div>
        <div class="recognition-insight">
            <div class="k">Inference time</div>
            <div class="v">{res["latency_ms"]:.1f}<span style="font-size:.68rem;color:#94a3b8;"> ms</span></div>
            <div class="s">CNN forward-pass pipeline</div>
        </div>
        <div class="recognition-insight">
            <div class="k">Top-3 mass</div>
            <div class="v">{res["top3_mass"]:.1f}%</div>
            <div class="s">Combined top candidates</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    btn_left, btn_right = st.columns(2, gap="small")

    with btn_left:
        with st.popover("Inspect Model Input & Telemetry", use_container_width=True):
            details = res["details"]
            sz = details["img_size"]
            st.markdown(f"**Normalized {sz}x{sz} Model Input**")
            st.caption("Exact centered grayscale image passed into the CNN.")
            st.image(res["preview_img"], caption=f"{sz}x{sz} Normalized Tensor", width=130, clamp=True)
            st.markdown(f"- **Tensor Shape:** `(1, {sz}, {sz}, 1)` (`float32`)")
            st.markdown(f"- **Cropped Bounding Box:** `{details['bbox']}`")
            st.markdown(f"- **Active Ink Coverage:** `{details['active_pct']:.1f}%`")
            st.markdown(f"- **Top-3 Probability Mass:** `{res['top3_mass']:.1f}%`")
            st.markdown(f"- **Inference Latency:** `{res['latency_ms']:.1f} ms`")

    with btn_right:
        with st.popover("Probability Distribution (Top-8)", use_container_width=True):
            st.markdown("**Top-8 Softmax Class Probabilities**")
            prob_df = pd.DataFrame(res["top8"])
            pred_display = res["pred_display"]
            chart = alt.Chart(prob_df).mark_bar(
                cornerRadiusTopLeft=6,
                cornerRadiusTopRight=6,
                size=22
            ).encode(
                x=alt.X("Class", sort=None, axis=alt.Axis(
                    labelAngle=0,
                    grid=False,
                    labelColor="#cbd5e1",
                    title=None,
                    domain=False,
                    ticks=False
                )),
                y=alt.Y("Probability", axis=alt.Axis(
                    grid=True,
                    gridColor="rgba(148,163,184,0.08)",
                    labelColor="#64748b",
                    title=None,
                    domain=False,
                    ticks=False
                )),
                color=alt.condition(
                    alt.datum.Class == pred_display,
                    alt.value("#38bdf8"),
                    alt.value("rgba(148, 163, 184, 0.22)")
                ),
                tooltip=[
                    alt.Tooltip("Class", title="Character"),
                    alt.Tooltip("Probability", title="Confidence (%)", format=".2f")
                ]
            ).properties(height=210, width=380).configure_view(strokeWidth=0)
            st.altair_chart(chart, use_container_width=True)


# ==========================================
# AUTHENTIC ABOUT PROJECT DIALOG
# ==========================================
@st.dialog("About Project & Technical Documentation", width="large")
def show_about_project_modal():
    st.markdown("""
    ### Multilingual Handwritten Character Recognition System
    **Author & Developer:** Muhammad Arslan  
    Built specifically for **isolated** single characters only: **isolated digits (0-9)**, **isolated English letters (A-Z)**, or **isolated Urdu characters (40 classes)**.  
    **Domain:** Deep Learning, Computer Vision & Multilingual Optical Character Recognition (OCR)

    ---

    #### 1. Project Purpose & Scope
    This system performs real-time handwritten character recognition across three distinct scripts for **isolated** single characters: **Digits (0-9)**, **English Alphabets (A-Z)**, and **Urdu Characters (40 Classes)**. Rather than relying on separate, disconnected scripts, the studio unifies all three script engines behind a single shared preprocessing pipeline that eliminates train-serve skew between static datasets and live freehand canvas strokes.

    #### 2. Datasets & Data Splits
    Each script model was trained and evaluated on dedicated benchmark datasets with strict separation between training and unseen evaluation sets:
    * **Digits - MNIST Dataset (10 Classes):**
      * **Total Samples:** 70,000 grayscale images (`28x28` pixels)
      * **Split:** 60,000 training images / 10,000 unseen test images
    * **English - EMNIST Letters Dataset (26 Classes):**
      * **Coverage:** All 26 isolated English letters (`A-Z`) evaluated using a stratified train / validation / test split across all 26 classes.
    * **Urdu - UHaT (Urdu Handwritten Text) Dataset (40 Classes):**
      * **Coverage:** 40 isolated Urdu character classes spanning *alif* (`ا`) through *bari yaa* (`ے`)
      * **Resolution Choice (`48x48`):** Unlike digits and English alphabets, Urdu characters rely on small diacritical dots (*nuqtay*: 1, 2, or 3 dots above or below the primary stroke) to differentiate letters such as `ب`, `پ`, `ت`, `ٹ`, and `ث`. Resampling to `48x48` preserves fine dot separation that gets lost at `28x28`.

    #### 3. Shared Preprocessing Pipeline
    Every drawing on the interactive canvas or uploaded image passes through `preprocessing.py` (automatically active):
    1. **Background & Alpha Normalization (`to_ink_array`):** Converts transparent RGBA canvas strokes or white-paper uploads into uniform dark-background ink intensity.
    2. **Tight Bounding-Box Cropping (`crop_to_ink`):** Removes empty margins around the character so off-center drawings are centered identically to dataset samples.
    3. **Aspect-Preserving Square Fitting & Resampling:** Scales the cropped glyph cleanly into `28x28` (MNIST/EMNIST) or `48x48` (UHaT) and normalizes pixel values to `[0.0, 1.0]`.

    #### 4. Model Performance Summary
    """)

    eval_df = pd.DataFrame([
        {
            "Script Engine": "Digits (MNIST)",
            "Classes": 10,
            "Input Tensor": "28 x 28 x 1",
            "Test Accuracy": "99.41%",
            "Macro F1": "0.9941",
        },
        {
            "Script Engine": "English (EMNIST)",
            "Classes": 26,
            "Input Tensor": "28 x 28 x 1",
            "Test Accuracy": "94.89%",
            "Macro F1": "0.9499",
        },
        {
            "Script Engine": "Urdu (UHaT)",
            "Classes": 40,
            "Input Tensor": "48 x 48 x 1",
            "Test Accuracy": "98.56%",
            "Macro F1": "0.9857",
        },
    ])
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

    st.markdown("""
    #### 5. Technologies & Tools Used
    * **Deep Learning & Modeling:** Python, TensorFlow, Keras (Convolutional Neural Networks with Dropout regularization & Softmax classification)
    * **Scientific Computing & Image Processing:** NumPy, Pillow (PIL), Scikit-Learn, Pandas
    * **Frontend & Interactive Visualization:** Streamlit, HTML5 Drawable Canvas (`streamlit-drawable-canvas`), Altair, Custom CSS3 & SVG Animations

    ---
    **Designed & Engineered by Muhammad Arslan**
    """)


# ==========================================
# MODEL & PREPROCESSING PIPELINE BRIDGE
# ==========================================
@st.cache_resource
def load_recognition_model(model_path):
    try:
        return tf.keras.models.load_model(model_path)
    except Exception:
        return None


def is_canvas_empty(image_data):
    if image_data is None:
        return True
    if image_data.shape[-1] == 4:
        rgb_max = float(np.max(image_data[:, :, :3]))
        alpha_max = float(np.max(image_data[:, :, 3]))
        return max(rgb_max, alpha_max) <= 10.0
    return float(np.max(image_data[:, :, :3])) <= 10.0


MULTI_CHAR_SENSITIVITY = 0.35
MIN_CONFIDENCE = 40.0


class RejectedInput(Exception):
    def __init__(self, kind, headline, detail, chips):
        super().__init__(headline)
        self.kind = kind
        self.headline = headline
        self.detail = detail
        self.chips = chips


def count_characters(ink_arr, sensitivity=MULTI_CHAR_SENSITIVITY):
    peak = float(np.max(ink_arr))
    if peak < 10.0:
        return 0
    ink = ink_arr > 0.3 * peak
    joined = ndimage.binary_dilation(ink, structure=np.ones((3, 3)), iterations=4)
    labels, n = ndimage.label(joined)
    if n <= 1:
        return n
    index = np.arange(1, n + 1)
    areas = np.asarray(ndimage.sum(ink, labels, index=index), dtype=np.float64)
    boxes = ndimage.find_objects(labels)
    main = int(np.argmax(areas))
    main_x0, main_x1 = boxes[main][1].start, boxes[main][1].stop
    characters = 1
    for i in range(n):
        if i == main:
            continue
        ratio = areas[i] / areas[main]
        x0, x1 = boxes[i][1].start, boxes[i][1].stop
        side_by_side = x1 <= main_x0 or x0 >= main_x1
        if ratio >= sensitivity or (ratio >= 0.12 and side_by_side):
            characters += 1
    return characters


def run_preprocessing_pipeline(pil_img, fn_name, img_size):
    raw_gray = np.array(pil_img.convert("L"), dtype=np.float32)
    ink_arr = to_ink_array(pil_img)
    inverted = bool(np.median(raw_gray) > 127.0)

    cropped = crop_to_ink(ink_arr, threshold=INK_THRESHOLD)
    if cropped is None:
        return None, None, None

    h_box, w_box = cropped.shape
    bbox_info = f"{w_box}x{h_box}px"
    active_ratio = float(np.mean(ink_arr > 25.5) * 100.0)

    source_pil = Image.fromarray(np.clip(ink_arr, 0, 255).astype(np.uint8), mode="L")
    prep_fn = PREPROCESS_FN_MAP.get(fn_name, preprocess_mnist)
    out_2d = np.array(prep_fn(source_pil), dtype=np.float32)

    preview_img = np.clip(out_2d / 255.0, 0.0, 1.0).astype(np.float32)
    model_tensor = preview_img.reshape(1, img_size, img_size, 1).astype(np.float32)

    details = {
        "inverted": inverted,
        "bbox": bbox_info,
        "active_pct": active_ratio,
        "tensor_max": float(np.max(preview_img)),
        "img_size": img_size,
        "fn_name": fn_name,
    }
    return model_tensor, preview_img, details


# ==========================================
# SIDEBAR (ENGINE INFO & ABOUT KEPT)
# ==========================================
def render_sidebar(cfg, resolved_path, img_size, fn_name, classes_text, history, avg_conf, avg_latency):
    with st.sidebar:
        st.markdown("""
        <div style="display: flex; align-items: center; gap: 12px; padding: 0.35rem 0 0.85rem 0;">
            <div style="background: linear-gradient(135deg, #38bdf8, #6366f1); padding: 9px; border-radius: 11px; box-shadow: 0 4px 16px rgba(56,189,248,0.28);">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2L2 7l10 5 10-5-10-5z"></path>
                    <path d="M2 17l10 5 10-5"></path>
                    <path d="M2 12l10 5 10-5"></path>
                </svg>
            </div>
            <div>
                <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.05rem; color: #f8fafc;">MHCRS Studio</div>
                <div style="font-size: 0.75rem; color: #64748b;">Multilingual Vision Suite</div>
            </div>
        </div>
        <div class="dev-badge">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <span style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; font-weight: 600;">Developer</span>
                <span style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.86rem; font-weight: 700; color: #f8fafc;">Muhammad Arslan</span>
            </div>
            <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 5px; line-height: 1.4;">
                For isolated single characters only: digits (0-9), English letters (A-Z), or Urdu characters (40 classes).
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b; font-weight: 700; margin-bottom: 0.45rem;">Quick Workflow</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background: rgba(15, 20, 32, 0.75); border: 1px solid rgba(148, 163, 184, 0.13); border-radius: 14px; padding: 13px; font-size: 0.84rem; color: #cbd5e1; line-height: 1.6;">
1. Pick script mode above the canvas.<br>
2. {cfg["prompt_text"]}<br>
3. Click <b>Run Recognition</b>.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 1.15rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b; font-weight: 700; margin-bottom: 0.45rem;">System & Documentation</div>', unsafe_allow_html=True)

        with st.popover("Model & Engine Specs", use_container_width=True):
            st.markdown(f"**Active Engine:** `{cfg['subtitle']} ({img_size}x{img_size})`")
            st.markdown(f"**Dataset:** {cfg['dataset_text']} ({classes_text})")
            st.markdown(f"**Data Split:** {cfg['split_text']}")
            st.markdown(f"**Test Accuracy:** `{cfg['accuracy_text']}`")
            st.markdown(f"**Macro F1 Score:** `{cfg['macro_f1_text']}`")
            st.markdown(f"**Parameters / Epochs:** `{cfg['params_text']}` params • `{cfg['epochs_text']}` epochs")
            st.markdown(f"**Session Telemetry:** `{len(history)} runs` • Avg Conf `{avg_conf}` • Avg Latency `{avg_latency}`")
            st.markdown(f"**Preprocessor:** `{fn_name}` (Auto-Invert & Shared Pipeline Active)")
            st.markdown(f"**Architecture:** `{cfg['arch_text']}`")
            st.markdown(f"**Weights File:** `{resolved_path if resolved_path else cfg['model_file']}`")

        if st.button("About Project", use_container_width=True):
            show_about_project_modal()


# ==========================================
# RECENT PREDICTIONS STRIP
# ==========================================
def render_recent_predictions():
    history = st.session_state.get("prediction_history", [])
    if not history:
        return

    st.markdown("<div style='margin-top: 1.35rem; padding-top: 1rem; border-top: 1px solid rgba(148, 163, 184, 0.12);'></div>", unsafe_allow_html=True)
    hdr_col1, hdr_col2 = st.columns([6, 1])
    with hdr_col1:
        st.markdown('<div style="font-size: 0.96rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.55rem;">Recent Predictions (Session Log)</div>', unsafe_allow_html=True)
    with hdr_col2:
        if st.button("Clear Log", use_container_width=True):
            st.session_state.prediction_history = []
            st.rerun()

    pills_html = []
    for idx, item in enumerate(history[:8]):
        latest_cls = "latest" if idx == 0 else ""
        pills_html.append(textwrap.dedent(f"""
        <div class="history-pill {latest_cls}">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #38bdf8; font-weight: 600;">{item["mode_short"]}</span>
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #64748b;">{item["latency_ms"]:.0f}ms</span>
            </div>
            <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.2rem; font-weight: 800; color: #f8fafc; margin-bottom: 2px;">
                {item["label"]}
            </div>
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: #94a3b8;">
                {item["confidence"]:.1f}% • +{item["margin"]:.1f}% gap
            </div>
        </div>
        """))

    st.markdown(f'<div class="history-strip">{"".join(pills_html)}</div>', unsafe_allow_html=True)


# ==========================================
# MAIN APPLICATION
# ==========================================
def main():
    inject_app_css()

    if "canvas_key" not in st.session_state:
        st.session_state.canvas_key = 0
    if "active_mode" not in st.session_state:
        st.session_state.active_mode = "Digits (0-9)"
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "rejection" not in st.session_state:
        st.session_state.rejection = None

    current_cfg = MODE_CONFIG[st.session_state.active_mode]
    resolved_model_path = resolve_artifact_path(current_cfg["model_file"])
    _, current_img_size, current_fn_name, current_classes_text = load_mode_metadata(current_cfg)

    history = st.session_state.prediction_history
    avg_latency = f"{np.mean([h['latency_ms'] for h in history]):.1f} ms" if history else "N/A"
    avg_conf = f"{np.mean([h['confidence'] for h in history]):.1f}%" if history else "N/A"

    render_sidebar(
        current_cfg,
        resolved_model_path,
        current_img_size,
        current_fn_name,
        current_classes_text,
        history,
        avg_conf,
        avg_latency,
    )

    st.markdown("""
    <div class="app-topbar">
        <div style="min-width:0;flex:1;">
            <h1 class="brand-title">Multilingual Handwritten Character Recognition</h1>
            <div style="font-size: 0.84rem; color: #94a3b8; margin-top: 3px;">
                Real-Time CNN Inference Across Digits, English & Urdu Scripts (Isolated Characters Only)
            </div>
            <div class="workspace-kicker" style="margin-top:12px;">MULTI-SCRIPT NEURAL RECOGNITION</div>
        </div>
        <svg class="signature-writing" viewBox="0 0 230 62" role="img" aria-label="Animated handwritten character strokes">
            <path d="M12 49 C19 30 27 12 34 11 C42 10 43 37 49 47 C55 33 62 18 69 17 C77 16 76 43 84 47 C91 50 98 38 103 29 C109 17 116 17 120 28 C124 39 119 49 111 49 C102 49 100 37 104 28" />
            <path d="M137 46 C143 36 149 24 157 23 C166 22 169 35 165 43 C161 51 148 51 145 42 C142 32 150 18 161 15 C173 12 181 23 180 35 C179 46 187 49 198 43" />
            <path d="M14 56 C62 59 117 57 214 55" />
        </svg>
    </div>
    """, unsafe_allow_html=True)

    # Project overview metrics (display only; values come from the existing project configuration)
    metric_a, metric_b, metric_c, metric_d = st.columns(4, gap="small")
    overview_metrics = [
        ("ACTIVE SCRIPT", current_cfg["subtitle"], "Selected recognition engine"),
        ("CHARACTER CLASSES", current_classes_text, "Supported isolated characters"),
        ("TEST ACCURACY", current_cfg["accuracy_text"], "Existing evaluation result"),
        ("SESSION RUNS", str(len(history)), "Predictions this session"),
    ]
    for metric_col, (metric_label, metric_value, metric_note) in zip(
        [metric_a, metric_b, metric_c, metric_d], overview_metrics
    ):
        with metric_col:
            st.markdown(f"""
            <div class="panel-box" style="min-height:112px; padding:14px 16px;">
                <div style="font-family:'JetBrains Mono',monospace;font-size:.66rem;letter-spacing:.12em;color:#7dd3fc;font-weight:700;">{metric_label}</div>
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.45rem;font-weight:800;color:#f8fafc;margin-top:7px;">{metric_value}</div>
                <div style="font-size:.72rem;color:#94a3b8;margin-top:3px;">{metric_note}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin:1.15rem 0 .85rem;">
        <div style="height:1px;flex:1;background:linear-gradient(90deg,rgba(56,189,248,.35),transparent);"></div>
        <span style="font-family:'JetBrains Mono',monospace;font-size:.68rem;letter-spacing:.14em;color:#64748b;">RECOGNITION WORKSPACE · DRAW / SCAN / RECOGNIZE</span>
        <div style="height:1px;flex:1;background:linear-gradient(90deg,transparent,rgba(129,140,248,.35));"></div>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_output = st.columns([1.05, 1.35], gap="large")
    input_pil = None

    with col_input:
        st.markdown('<div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; font-weight: 700; margin-bottom: 0.4rem;">1. Select Recognition Model</div>', unsafe_allow_html=True)
        selected_mode = st.radio(
            "Model Selector",
            list(MODE_CONFIG.keys()),
            index=list(MODE_CONFIG.keys()).index(st.session_state.active_mode),
            horizontal=True,
            label_visibility="collapsed"
        )
        if selected_mode != st.session_state.active_mode:
            st.session_state.active_mode = selected_mode
            st.session_state.rejection = None
            st.rerun()

        cfg = MODE_CONFIG[st.session_state.active_mode]
        labels, img_size, fn_name, classes_text = load_mode_metadata(cfg)
        model_path = resolve_artifact_path(cfg["model_file"])
        model = load_recognition_model(model_path) if model_path else None

        st.markdown("<div style='margin-top: 0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; font-weight: 700; margin-bottom: 0.4rem;">2. Provide Character Input</div>', unsafe_allow_html=True)

        input_source = st.radio(
            "Input Mode",
            ["Interactive Canvas", "Upload Image"],
            horizontal=True,
            label_visibility="collapsed"
        )

        if input_source == "Interactive Canvas":
            ctrl1, ctrl2 = st.columns([2.2, 1])
            with ctrl1:
                stroke_width = st.slider("Pen Stroke Width", 8, 36, 18)
            with ctrl2:
                st.markdown("<div style='margin-top: 1.65rem;'></div>", unsafe_allow_html=True)
                if st.button("Clear Pad", use_container_width=True):
                    st.session_state.canvas_key += 1
                    st.session_state.rejection = None
                    st.rerun()

            st.markdown('<div class="canvas-stage">', unsafe_allow_html=True)
            canvas_result = st_canvas(
                fill_color="#000000",
                stroke_width=stroke_width,
                stroke_color="#FFFFFF",
                background_color="#000000",
                update_streamlit=True,
                return_image_data=True,
                height=305,
                width=305,
                drawing_mode="freedraw",
                key=f"canvas_{st.session_state.canvas_key}"
            )
            st.markdown("</div>", unsafe_allow_html=True)
            st.caption("Note: For isolated single characters only.")

            if canvas_result is not None and not is_canvas_empty(canvas_result.image_data):
                input_pil = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA")
        else:
            uploaded_file = st.file_uploader(
                "Upload character image (PNG, JPG, JPEG, BMP)",
                type=["png", "jpg", "jpeg", "bmp"],
                label_visibility="collapsed"
            )
            if uploaded_file is not None:
                # Copy the uploaded bytes into PIL immediately. Streamlit reruns the script
                # after upload, so seek to the beginning before decoding.
                uploaded_file.seek(0)
                input_pil = Image.open(uploaded_file).convert("RGBA")
                image_w, image_h = input_pil.size

                # IMPORTANT: use a genuine Streamlit container. Markdown <div> tags
                # cannot wrap sibling Streamlit elements, which caused the preview
                # to render outside the intended input panel in the previous UI.
                with st.container(key="uploaded-preview"):
                    st.image(input_pil, width=320)
                    st.caption(
                        f"{uploaded_file.name}  ·  {image_w} × {image_h}px  ·  "
                        f"{uploaded_file.size / 1024:.1f} KB"
                    )
            else:
                st.markdown("""
                <div class="canvas-stage" style="min-height: 255px; flex-direction: column; color: #64748b; text-align: center;">
                    <div style="font-size:2rem;margin-bottom:8px;">⌁</div>
                    <div style="font-weight: 600; color: #cbd5e1; margin-bottom: 4px;">Your character preview will appear here</div>
                    <div style="font-size: 0.82rem;">Upload one isolated digit, English letter or Urdu character.</div>
                    <div style="font-size: 0.72rem;color:#64748b;margin-top:8px;">PNG · JPG · JPEG · BMP</div>
                </div>
                """, unsafe_allow_html=True)
            st.caption("For best results, upload one clearly written, isolated character.")

        st.markdown("<div style='margin-top: 0.9rem;'></div>", unsafe_allow_html=True)
        trigger_inference = st.button("Run Recognition", type="primary", use_container_width=True)

    with col_output:
        st.markdown('<div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; font-weight: 700; margin-bottom: 0.4rem;">3. Recognition Output</div>', unsafe_allow_html=True)

        if trigger_inference:
            if input_pil is None:
                st.warning("Draw a character on the pad or upload an image before running recognition.")
            elif model is None:
                st.error(f"Weights file `{cfg['model_file']}` was not found or failed to load.")
            else:
                with st.spinner("Running CNN forward pass..."):
                    start_time = time.time()
                    try:
                        img_input, preview_img, details = run_preprocessing_pipeline(
                            input_pil, fn_name=fn_name, img_size=img_size
                        )
                        if img_input is None:
                            st.warning("No ink detected above threshold. Draw or upload a clear character.")
                            st.stop()

                        char_count = count_characters(to_ink_array(input_pil))
                        if char_count > 1:
                            raise RejectedInput(
                                "multi",
                                "Multiple Characters Detected",
                                "This system reads one isolated character at a time. Clear the pad and draw a single character.",
                                [f"Detected: {char_count} characters", "Required: 1 character"],
                            )

                        predictions = model.predict(img_input, verbose=0)[0]
                        is_urdu = cfg["is_urdu"]

                        if len(predictions) != len(labels):
                            st.error(f"Model output size ({len(predictions)}) does not match expected classes ({len(labels)}).")
                            st.stop()

                        sorted_idx = np.argsort(predictions)[::-1]
                        pred_idx = int(sorted_idx[0])
                        second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else pred_idx

                        confidence = float(predictions[pred_idx] * 100.0)
                        if confidence < MIN_CONFIDENCE:
                            raise RejectedInput(
                                "unsure",
                                "Character Not Recognized",
                                "The model could not match this drawing to any known character with enough confidence. Draw one character clearly, centered and large.",
                                [f"Confidence: {confidence:.1f}%", f"Minimum: {MIN_CONFIDENCE:.0f}%"],
                            )
                        second_conf = float(predictions[second_idx] * 100.0)
                        margin = max(0.0, confidence - second_conf)
                        top3_mass = float(np.sum(predictions[sorted_idx[:3]]) * 100.0)
                        calc_ms = (time.time() - start_time) * 1000.0

                        pred_display = format_label(labels[pred_idx], is_urdu=is_urdu)
                        second_display = format_label(labels[second_idx], is_urdu=is_urdu)
                        tier_text, tier_color, tier_bg = certainty_tier(confidence)

                        top3_list = [
                            {
                                "label": format_label(labels[int(i)], is_urdu=is_urdu),
                                "prob": float(predictions[int(i)] * 100.0),
                            }
                            for i in sorted_idx[:3]
                        ]
                        top8_rows = [
                            {
                                "Class": format_label(labels[int(i)], is_urdu=is_urdu),
                                "Probability": float(predictions[int(i)] * 100.0),
                            }
                            for i in sorted_idx[:8]
                        ]

                        st.session_state.last_result = {
                            "subtitle": cfg["subtitle"],
                            "pred_display": pred_display,
                            "second_display": second_display,
                            "second_conf": second_conf,
                            "confidence": confidence,
                            "margin": margin,
                            "top3_mass": top3_mass,
                            "latency_ms": calc_ms,
                            "tier_text": tier_text,
                            "tier_color": tier_color,
                            "tier_bg": tier_bg,
                            "top3": top3_list,
                            "top8": top8_rows,
                            "preview_img": preview_img,
                            "details": details,
                        }

                        st.session_state.prediction_history.insert(0, {
                            "mode_short": cfg["subtitle"],
                            "label": pred_display,
                            "confidence": confidence,
                            "margin": margin,
                            "latency_ms": calc_ms,
                        })
                        st.session_state.prediction_history = st.session_state.prediction_history[:12]
                        st.session_state.rejection = None
                        st.rerun()

                    except RejectedInput as rejection:
                        st.session_state.last_result = None
                        st.session_state.rejection = {
                            "kind": rejection.kind,
                            "headline": rejection.headline,
                            "detail": rejection.detail,
                            "chips": rejection.chips,
                        }
                    except Exception as e:
                        st.error(f"Inference Error: {str(e)}")

        res = st.session_state.last_result
        rejection_state = st.session_state.rejection
        if rejection_state is not None:
            render_rejection_card(rejection_state, cfg)
        elif res is not None:
            render_merged_output_hero(res)
            render_output_details(res)
        else:
            render_animated_standby(
                st.session_state.active_mode, cfg, current_img_size, current_classes_text
            )

    render_recent_predictions()


if __name__ == "__main__":
    main()