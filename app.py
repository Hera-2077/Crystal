"""Diamond Cut Studio: interface Streamlit pour le modèle entraîné dans le notebook."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


st.set_page_config(page_title="Diamond Cut Studio", page_icon="◇", layout="wide")

DEFAULT_ARTIFACT_DIR = Path(os.getenv("DIAMONDS_ARTIFACT_DIR", "artifacts_diamonds_cut"))
DEFAULT_CSV_PATH = Path(os.getenv("DIAMONDS_CSV", "diamonds.csv"))
WEIGHTS_FILE = "diamonds_cut_ann_weights.npz"
PREPROCESSOR_FILE = "preprocessor.joblib"
METADATA_FILE = "metadata.json"
FALLBACK_FEATURES = ["carat", "color", "clarity", "depth", "table", "price", "x", "y", "z"]
FALLBACK_CLASSES = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
FALLBACK_OPTIONS = {"color": list("DEFGHIJ"), "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]}
DEFAULT_VALUES = {"carat": 0.7, "depth": 61.5, "table": 57.0, "price": 2500.0, "x": 5.7, "y": 5.7, "z": 3.5}

st.markdown("""
<style>
:root { color-scheme: dark; --ink:#f2f0e9; --muted:#a8b5be; --line:rgba(204,218,225,.13); --gold:#d8bd82; --teal:#7fc7bf; }
.stApp { color:var(--ink); background:radial-gradient(ellipse at 78% 7%,rgba(41,88,104,.31),transparent 34%),radial-gradient(ellipse at 6% 44%,rgba(90,77,57,.12),transparent 32%),linear-gradient(145deg,#08131d 0%,#101d28 55%,#0b1720 100%); }
[data-testid="stHeader"] { background:rgba(8,19,29,.72); }
[data-testid="stMain"] { background:transparent; }
section.main > div { max-width:1240px; padding-top:1.4rem; }
[data-testid="stSidebar"] { background:#f1f0eb; border-right:1px solid #d9d7cf; }
[data-testid="stSidebar"] > div { padding:1.25rem 1rem 1.5rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.7rem; }
[data-testid="stSidebar"] .side-brand { display:flex; align-items:center; gap:.7rem; padding:.85rem .8rem; border:1px solid #d9d7cf; border-radius:14px; background:linear-gradient(140deg,#fbfaf6,#e9e8e1); box-shadow:0 6px 18px rgba(24,43,52,.06); }
[data-testid="stSidebar"] .side-mark { color:#967b46; font-size:1.8rem; line-height:1; }
[data-testid="stSidebar"] .side-brand b { display:block; color:#172d39; font-size:.71rem; letter-spacing:.12em; }
[data-testid="stSidebar"] .side-brand small { color:#63727a; font-size:.72rem; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#192d38!important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { opacity:.82; }
[data-testid="stSidebar"] div[data-baseweb="input"] > div,
[data-testid="stSidebar"] div[data-baseweb="select"] > div { background:#fff!important; border:1px solid #c9c8c1!important; color:#192d38!important; box-shadow:none!important; }
[data-testid="stSidebar"] input,[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] div[data-baseweb="select"] span { background:transparent!important; color:#192d38!important; -webkit-text-fill-color:#192d38!important; }
[data-testid="stSidebar"] input,[data-testid="stSidebar"] textarea { background:transparent!important; color:#192d38!important; -webkit-text-fill-color:#192d38!important; }
[data-testid="stSidebar"] div[data-baseweb="input"] > div:hover,
[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover { border-color:#738992!important; }
[data-testid="stSidebar"] div[data-baseweb="input"] > div:focus-within,
[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within { border-color:#173a45!important; box-shadow:0 0 0 2px rgba(23,58,69,.13)!important; }
[data-testid="stSidebar"] [data-testid="stButton"] button { color:#17313d; border-color:#bfc7c6; }
h1,h2,h3 { color:var(--ink); }
h1 { font-family:Georgia,'Times New Roman',serif; font-weight:500; letter-spacing:-.045em; }
h2,h3 { letter-spacing:-.025em; }
p, label, .stMarkdown { color:var(--ink); }
.eyebrow { text-transform:uppercase; letter-spacing:.2em; color:var(--gold); font-size:.69rem; font-weight:700; }
.subtle { color:var(--muted)!important; }
.topline { display:flex; align-items:center; justify-content:space-between; padding:.45rem 0 1.15rem; border-bottom:1px solid var(--line); margin-bottom:2rem; }
.hero-cta { display:inline-flex; align-items:center; gap:.55rem; margin-top:1rem; padding:.83rem 1.15rem; border-radius:10px; background:linear-gradient(110deg,#e0c98f,#bda66f); color:#12222b!important; font-weight:700; text-decoration:none!important; box-shadow:0 8px 22px rgba(0,0,0,.2); transition:transform .18s ease,box-shadow .18s ease; }
.hero-cta:hover { transform:translateY(-2px); box-shadow:0 12px 28px rgba(0,0,0,.28); }
#prediction-form { scroll-margin-top:1.5rem; }
.brand { display:flex; gap:.75rem; align-items:center; font-size:.79rem; font-weight:700; letter-spacing:.17em; color:#f1eee5; }
.brandmark { color:var(--gold); font-size:1.8rem; line-height:1; }
.status { color:#bce2d1; border:1px solid rgba(127,199,191,.25); border-radius:99px; padding:.38rem .7rem; font-size:.75rem; background:rgba(47,103,88,.14); }
.status.off { color:#e2c89c; border-color:rgba(216,189,130,.28); background:rgba(105,80,39,.14); }
.hero { position:relative; overflow:hidden; border:1px solid var(--line); border-radius:24px; padding:clamp(1.4rem,4vw,3.3rem); background:linear-gradient(112deg,rgba(22,40,53,.91),rgba(13,26,37,.79)); box-shadow:0 28px 90px rgba(0,0,0,.24); }
.hero:after { content:''; position:absolute; inset:0; pointer-events:none; background:linear-gradient(125deg,transparent 35%,rgba(255,255,255,.025) 35.1%,transparent 35.4%,transparent 71%,rgba(255,255,255,.025) 71.1%,transparent 71.35%); }
.hero h1 { font-size:clamp(2.6rem,6.5vw,5.6rem); line-height:.99; margin:.7rem 0 1rem; max-width:700px; }
.hero-copy { max-width:540px; color:#b3c0c6; line-height:1.75; font-size:1.02rem; }
.hero-art { width:min(100%,390px); margin:0 auto; filter:drop-shadow(0 0 34px rgba(119,190,202,.19)); animation:float 7s ease-in-out infinite; }
@keyframes float { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)} }
.metric-strip { display:flex; gap:.8rem; flex-wrap:wrap; margin-top:1.6rem; }
.metric-chip { border:1px solid var(--line); border-radius:12px; padding:.82rem 1rem; background:rgba(255,255,255,.035); min-width:130px; min-height:66px; margin:.7rem 0 .55rem; }
.metric-chip b { display:block; color:#f1eee5; font-size:1rem; }
.metric-chip span { color:var(--muted); font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; }
.section-head { padding:1.45rem 0 1.15rem; border-bottom:1px solid var(--line); margin:0 0 1.65rem; }
.section-head p { color:var(--muted); margin:.2rem 0 0; }
.glass { border:1px solid var(--line); border-radius:18px; background:linear-gradient(145deg,rgba(255,255,255,.055),rgba(255,255,255,.018)); padding:1.1rem 1.2rem; box-shadow:0 12px 34px rgba(0,0,0,.12); }
.facet-card { border:1px solid rgba(216,189,130,.2); background:linear-gradient(145deg,rgba(91,78,54,.15),rgba(255,255,255,.025)); border-radius:20px; padding:1.6rem; }
.result-card { border:1px solid rgba(216,189,130,.34); background:radial-gradient(ellipse at 8% 0%,rgba(182,151,92,.16),transparent 50%),linear-gradient(135deg,rgba(28,48,59,.96),rgba(12,25,35,.96)); border-radius:22px; padding:1.5rem; animation:rise .45s ease-out both; }
@keyframes rise { from{opacity:0;transform:translateY(9px)} to{opacity:1;transform:translateY(0)} }
[data-testid="stMetric"] { border:1px solid var(--line); border-radius:14px; background:rgba(255,255,255,.045); padding:.85rem 1rem; }
[data-testid="stMetricLabel"] p { color:var(--muted)!important; }
[data-testid="stMetricValue"] { color:#f2eee4!important; }
[data-testid="stTabs"] [role="tablist"] { gap:.45rem; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button[role="tab"] { border:1px solid transparent; border-radius:11px 11px 0 0; padding:.7rem 1rem; color:#aab8c0; transition:all .18s ease; }
[data-testid="stTabs"] button[role="tab"]:hover { background:rgba(255,255,255,.055); color:#fff; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#f1dfb5; border-color:var(--line); border-bottom-color:#172632; background:rgba(216,189,130,.075); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:#d8bd82; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line); border-radius:16px; background:rgba(255,255,255,.025); }
section.main [data-testid="stWidgetLabel"] p { color:#d6d9d5; font-size:.86rem; }
section.main div[data-baseweb="input"] > div, section.main div[data-baseweb="select"] > div { background:#14232e; border-color:#435762; border-radius:10px; color:#f2f0e9; min-height:2.75rem; }
section.main input, section.main textarea { color:#f2f0e9!important; caret-color:#e0c98f; }
section.main input::placeholder, section.main textarea::placeholder { color:#aab8c0!important; opacity:1; }
section.main div[data-baseweb="select"] span { color:#f2f0e9!important; }
section.main div[data-baseweb="input"] > div:hover, section.main div[data-baseweb="select"] > div:hover { border-color:#788b91; }
section.main div[data-baseweb="input"] > div:focus-within, section.main div[data-baseweb="select"] > div:focus-within { border-color:#d8bd82; box-shadow:0 0 0 2px rgba(216,189,130,.17); }
div[data-baseweb="popover"] { background:#172833; border:1px solid #52656e; border-radius:10px; box-shadow:0 14px 36px rgba(0,0,0,.34); }
div[data-baseweb="popover"] ul { background:#172833; }
div[data-baseweb="popover"] li,div[data-baseweb="popover"] [role="option"] { color:#f2f0e9!important; }
div[data-baseweb="popover"] li:hover,div[data-baseweb="popover"] [role="option"]:hover { background:#29414d!important; }
[data-testid="stForm"] { padding:1.25rem 1.3rem; border:1px solid var(--line); border-radius:18px; background:rgba(255,255,255,.025); }
[data-testid="stForm"] [data-testid="stMarkdownContainer"] strong { display:block; color:#e2ca96; letter-spacing:.035em; padding:.25rem 0 .45rem; border-bottom:1px solid rgba(204,218,225,.1); margin:.25rem 0 .2rem; }
[data-testid="stForm"] [data-testid="stHorizontalBlock"] { column-gap:1.1rem; }
[data-testid="stForm"] [data-testid="stFormSubmitButton"] { margin-top:.8rem; }
div.stButton > button, div[data-testid="stFormSubmitButton"] button, div[data-testid="stDownloadButton"] button { border-radius:10px; transition:transform .18s ease,box-shadow .18s ease,background .18s ease; }
div.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover, div[data-testid="stDownloadButton"] button:hover { transform:translateY(-2px); box-shadow:0 8px 24px rgba(0,0,0,.22); }
div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] { color:#12222b; background:linear-gradient(110deg,#e0c98f,#bda66f); border:0; font-weight:700; min-height:2.9rem; }
[data-testid="stAlert"] { border-radius:12px; margin:.8rem 0; }
[data-testid="stAlert"] p { color:inherit; }
section.main [data-testid="stFileUploader"] { color:#edf0ec!important; }
section.main [data-testid="stFileUploaderDropzone"] { background:#14232e!important; border:1px dashed #71858d!important; border-radius:14px; }
section.main [data-testid="stFileUploaderDropzone"] p,
section.main [data-testid="stFileUploaderDropzone"] span,
section.main [data-testid="stFileUploaderDropzone"] small { color:#edf0ec!important; }
section.main [data-testid="stFileUploaderDropzone"] button { color:#172d39!important; background:#e0c98f!important; border:1px solid #d0b778!important; }
section.main [data-testid="stFileUploaderDropzone"] button:hover { background:#ecd8a8!important; }
section.main [data-testid="stFileUploaderFileName"] { color:#edf0ec!important; }
section.main [data-testid="stDownloadButton"] button,
section.main button[data-testid="stDownloadButton"] { color:#172d39!important; background:linear-gradient(110deg,#e0c98f,#bda66f)!important; border:1px solid #d0b778!important; font-weight:700; }
section.main [data-testid="stDownloadButton"] button:hover,
section.main button[data-testid="stDownloadButton"]:hover { color:#12222b!important; background:#ecd8a8!important; border-color:#e0c98f!important; }
.stTooltipIcon svg { color:#d8bd82; }
.stForm [data-testid="stCaptionContainer"] { color:#b5c0c4; }
.footer { border-top:1px solid var(--line); margin-top:3rem; padding:1rem 0 1.5rem; color:#81919a; font-size:.76rem; }
@media(max-width:700px) { section.main > div{padding:1rem .85rem}.topline{margin-bottom:1.3rem}.hero{padding:1.3rem;border-radius:18px}.hero h1{font-size:2.7rem}.hero-art{max-width:230px;margin-top:1rem}.metric-chip{min-width:calc(50% - .5rem);padding:.72rem .75rem}.section-head{padding:1.1rem 0 .9rem;margin-bottom:1.2rem}[data-testid="stForm"]{padding:.9rem .85rem}[data-testid="stForm"] [data-testid="stHorizontalBlock"]{column-gap:.55rem}[data-testid="stSidebar"]{padding-top:.5rem}.footer span{float:none!important;display:block;margin-top:.45rem} }
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important}}
/* La sidebar reste en surface claire même avec le thème Streamlit sombre. Ces
   règles sont placées après les styles généraux des widgets pour les dominer. */
section[data-testid="stSidebar"] [data-testid="stTextInput"] input,
div[data-testid="stSidebar"] [data-testid="stTextInput"] input { background:#fff!important; color:#172d39!important; -webkit-text-fill-color:#172d39!important; caret-color:#173a45!important; border-radius:9px!important; }
section[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder,
div[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder { color:#657780!important; -webkit-text-fill-color:#657780!important; opacity:1!important; }
section[data-testid="stSidebar"] [data-baseweb="input"] > div,
div[data-testid="stSidebar"] [data-baseweb="input"] > div { background:#fff!important; border:1px solid #c9c8c1!important; box-shadow:none!important; }
section[data-testid="stSidebar"] [data-baseweb="input"] > div:focus-within,
div[data-testid="stSidebar"] [data-baseweb="input"] > div:focus-within { border-color:#173a45!important; box-shadow:0 0 0 2px rgba(23,58,69,.13)!important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_artifacts(artifact_dir: str):
    folder = Path(artifact_dir).expanduser()
    paths = {"weights": folder / WEIGHTS_FILE, "preprocessor": folder / PREPROCESSOR_FILE, "metadata": folder / METADATA_FILE}
    missing = [f"{key}: {path}" for key, path in paths.items() if not path.is_file()]
    if missing:
        return None, None, None, missing
    try:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        config = metadata["config"]
        classes = metadata["classes"]
        input_dim = len(metadata["transformed_feature_order"])
        inputs = tf.keras.Input(shape=(input_dim,), dtype="float32")
        x = inputs
        for width in config["widths"]:
            x = tf.keras.layers.Dense(
                int(width),
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(float(config["l2"])),
            )(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Dropout(float(config["dropout"]))(x)
        outputs = tf.keras.layers.Dense(len(classes), activation="softmax")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        with np.load(paths["weights"]) as archive:
            weights = [archive[f"weight_{i:02d}"] for i in range(len(model.get_weights()))]
        model.set_weights(weights)
        preprocessor = joblib.load(paths["preprocessor"])
        return model, preprocessor, metadata, []
    except Exception as exc:
        return None, None, None, [f"Chargement impossible ({type(exc).__name__}): {exc}"]


def category_options(preprocessor: Any, metadata: dict) -> dict[str, list[str]]:
    options = {key: value[:] for key, value in FALLBACK_OPTIONS.items()}
    try:
        cat_pipe = preprocessor.named_transformers_["cat"]
        encoder = cat_pipe.named_steps["onehot"]
        cat_cols = list(preprocessor.transformers_[1][2])
        for col, values in zip(cat_cols, encoder.categories_):
            options[col] = [str(value) for value in values]
    except Exception:
        pass
    return options


def validate_frame(frame: pd.DataFrame, required: list[str], options: dict[str, list[str]]):
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError("Colonnes requises absentes : " + ", ".join(missing))
    data = frame[required].copy()
    reasons = pd.Series("", index=data.index, dtype="object")
    numeric_bounds = {"carat": (0, 100), "depth": (0, 100), "table": (0, 100), "price": (0, 10_000_000), "x": (0, 100), "y": (0, 100), "z": (0, 100)}
    for col in required:
        if col in numeric_bounds:
            data[col] = pd.to_numeric(data[col], errors="coerce")
            lo, hi = numeric_bounds[col]
            invalid = data[col].isna() | ~np.isfinite(data[col]) | (data[col] < lo) | (data[col] > hi)
            reasons.loc[invalid & (reasons == "")] = f"{col}: manquant, non numérique, non fini ou hors limites [{lo}, {hi}]"
        elif col in options:
            data[col] = data[col].astype("string").str.strip()
            invalid = data[col].isna() | ~data[col].isin(options[col])
            reasons.loc[invalid & (reasons == "")] = f"{col}: valeur manquante ou inconnue"
        else:
            invalid = data[col].isna()
            reasons.loc[invalid & (reasons == "")] = f"{col}: valeur manquante"
    valid = reasons.eq("")
    return data, valid, reasons


def predict(frame: pd.DataFrame, model, preprocessor, classes: list[str], required: list[str]):
    transformed = preprocessor.transform(frame[required])
    probabilities = model.predict(np.asarray(transformed, dtype="float32"), verbose=0)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Le nombre de probabilités du modèle ne correspond pas aux classes des métadonnées.")
    result = frame.copy()
    ids = probabilities.argmax(axis=1)
    result["prediction_cut"] = [classes[int(i)] for i in ids]
    for index, label in enumerate(classes):
        result[f"prob_{label}"] = probabilities[:, index]
    return result, probabilities


with st.sidebar:
    st.markdown('<div class="side-brand"><span class="side-mark">◇</span><div><b>DIAMOND CUT STUDIO</b><small>Atelier de prédiction</small></div></div>', unsafe_allow_html=True)
    st.markdown("### Configuration des sources")
    artifact_dir = st.text_input("Dossier des artefacts", value=str(DEFAULT_ARTIFACT_DIR))
    csv_path = st.text_input("CSV pour l’exploration", value=str(DEFAULT_CSV_PATH))

model, preprocessor, metadata, load_errors = load_artifacts(artifact_dir)
required = (metadata or {}).get("feature_columns", FALLBACK_FEATURES)
classes = (metadata or {}).get("classes", FALLBACK_CLASSES)
options = category_options(preprocessor, metadata or {}) if preprocessor else FALLBACK_OPTIONS

status_class = "status" if model else "status off"
status_label = "Modèle opérationnel" if model else "Artefacts requis"
st.markdown(f'''<div class="topline"><div class="brand"><span class="brandmark">◇</span><span>DIAMOND CUT STUDIO</span></div><span class="{status_class}">◈ &nbsp;{status_label}</span></div>''', unsafe_allow_html=True)
hero_left, hero_right = st.columns([1.45, .85], vertical_alignment="center")
with hero_left:
    st.markdown('<div class="hero"><div class="eyebrow">Un regard précis sur la matière</div><h1>Chaque facette<br>révèle sa coupe.</h1><p class="hero-copy">Une estimation claire de la catégorie de coupe à partir des caractéristiques du diamant, portée par un modèle de classification entraîné et documenté.</p></div>', unsafe_allow_html=True)
    metric_cols = st.columns(3)
    metrics = [
        (str(len(classes)), "catégories"),
        ("ANN prêt" if model else "En attente", "statut du modèle"),
        (f"F1 test · {metadata['test_metrics']['f1_macro']:.1%}" if metadata and metadata.get("test_metrics", {}).get("f1_macro") is not None else "Non disponible", "métrique finale"),
    ]
    for col, (value, label) in zip(metric_cols, metrics):
        with col:
            st.markdown(f'<div class="metric-chip"><b>{value}</b><span>{label}</span></div>', unsafe_allow_html=True)
    active_section = st.session_state.get("section", "Prédiction")
    if active_section == "Prédiction":
        st.markdown('<a class="hero-cta" href="#prediction-form">Commencer une prédiction <span aria-hidden="true">→</span></a>', unsafe_allow_html=True)
    else:
        st.button("Commencer une prédiction  →", type="primary", key="hero_predict", on_click=lambda: st.session_state.update(section="Prédiction"))
with hero_right:
    # Illustration vectorielle locale : aucun chargement d’image externe requis.
    st.markdown('''<div class="facet-card"><div class="eyebrow">Lumière · matière · précision</div><svg class="hero-art" viewBox="0 0 400 400" role="img" aria-label="Illustration géométrique d’un diamant facetté"><defs><linearGradient id="gemTop" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#e9dfc5"/><stop offset=".48" stop-color="#9cc6cc"/><stop offset="1" stop-color="#5a8798"/></linearGradient><linearGradient id="gemBody" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#93c5ca"/><stop offset=".5" stop-color="#d8d4c7"/><stop offset="1" stop-color="#567d8c"/></linearGradient><radialGradient id="halo"><stop stop-color="#b8d9d7" stop-opacity=".28"/><stop offset="1" stop-color="#b8d9d7" stop-opacity="0"/></radialGradient></defs><circle cx="200" cy="190" r="165" fill="url(#halo)"/><circle cx="200" cy="190" r="145" fill="none" stroke="#d8bd82" stroke-opacity=".18"/><path d="M85 145 125 88h150l40 57-115 170z" fill="url(#gemBody)" stroke="#e3e1d5" stroke-opacity=".82" stroke-width="2"/><path d="m85 145 78 10 37-67 37 67 78-10M125 88l38 67-78-10m190 0-75 0 37-57M163 155l37 160 37-160M85 145l78 10m152-10-78 10M125 88h150" fill="none" stroke="#f8f4e9" stroke-opacity=".62" stroke-width="1.4"/><path d="m163 155 37-67 37 67-37 160z" fill="url(#gemTop)" fill-opacity=".45"/><path d="M72 120 48 96m282 25 22-25M90 300l-19 22m239-22 19 22" stroke="#d8bd82" stroke-opacity=".65" stroke-width="2"/><path d="M200 42v25m0 247v24M52 190h24m248 0h24" stroke="#d8bd82" stroke-opacity=".38"/></svg><div style="text-align:center;color:#aab8c0;font-size:.75rem;letter-spacing:.12em;text-transform:uppercase">Une lecture, cinq nuances</div></div>''', unsafe_allow_html=True)

if not model:
    st.warning("Le modèle attend ses fichiers sauvegardés. L’exploration reste disponible si le CSV est configuré.")
    with st.expander("Vérifier les artefacts requis", expanded=True):
        st.write("Dossier :", str(Path(artifact_dir).expanduser().resolve()))
        st.code("\n".join([WEIGHTS_FILE, PREPROCESSOR_FILE, METADATA_FILE]))
        for error in load_errors:
            st.error(error)

st.markdown('<div style="height:1.2rem"></div>', unsafe_allow_html=True)
section = st.radio("Navigation", ["Prédiction", "Prédiction en lot", "Explorer", "Le modèle"], horizontal=True, label_visibility="collapsed", key="section")

if section == "Prédiction":
    st.markdown('<div id="prediction-form"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-head"><div class="eyebrow">01 / Estimation</div><h2>Décrire le diamant</h2><p>Renseignez les mesures connues. Le modèle calcule une probabilité estimée pour chaque catégorie.</p></div>', unsafe_allow_html=True)
    st.caption("Les unités numériques suivent le jeu diamonds.csv : carat, profondeur/table en %, dimensions en mm et prix dans l’unité de la source.")
    with st.form("single_prediction"):
        values = {}
        groups = [("Caractéristiques", ["carat", "color", "clarity"]), ("Proportions", ["depth", "table"]), ("Dimensions", ["x", "y", "z"]), ("Prix", ["price"])]
        grouped = {feature for _, fields in groups for feature in fields}
        groups.extend([("Autres variables", [feature for feature in required if feature not in grouped])] if any(feature not in grouped for feature in required) else [])
        for title, fields in groups:
            fields = [feature for feature in fields if feature in required]
            if not fields:
                continue
            st.markdown(f"**{title}**")
            cols = st.columns(min(3, len(fields)))
            for i, feature in enumerate(fields):
                with cols[i % len(cols)]:
                    if feature in options:
                        vals = options[feature] or FALLBACK_OPTIONS.get(feature, [""])
                        values[feature] = st.selectbox(feature.capitalize(), vals, index=min(len(vals)-1, len(vals)//2), key=f"single_{feature}")
                    elif feature in DEFAULT_VALUES:
                        step = .01 if feature in ("carat", "depth", "table", "x", "y", "z") else 1.0
                        values[feature] = st.number_input(feature.capitalize(), min_value=0.0, max_value=float({"carat":100,"depth":100,"table":100,"price":10_000_000,"x":100,"y":100,"z":100}.get(feature, 10_000_000)), value=float(DEFAULT_VALUES[feature]), step=step, help="Valeur mesurée dans les unités du fichier source.")
                    else:
                        values[feature] = st.text_input(feature.capitalize())
        submitted = st.form_submit_button("Estimer la catégorie", type="primary", disabled=not bool(model))
    if submitted and model:
        frame, valid, reasons = validate_frame(pd.DataFrame([values]), required, options)
        if not valid.iloc[0]:
            st.error(reasons.iloc[0])
        else:
            try:
                prediction, probs = predict(frame, model, preprocessor, classes, required)
                winner = prediction.loc[prediction.index[0], "prediction_cut"]
                confidence = float(probs[0].max())
                left, right = st.columns([.85, 1.5])
                with left:
                    st.markdown(f'<div class="result-card"><div class="eyebrow">Lecture du modèle</div><h2 style="font-size:2.4rem;margin:.5rem 0">{winner}</h2><p class="subtle">Catégorie estimée</p><div style="font-size:2rem;color:#e0c98f;font-family:Georgia,serif">{confidence:.1%}</div><p class="subtle">probabilité estimée</p></div>', unsafe_allow_html=True)
                with right:
                    st.markdown('<div class="eyebrow">Répartition des probabilités</div>', unsafe_allow_html=True)
                    chart = pd.DataFrame({"Catégorie": classes, "Probabilité": probs[0]}).set_index("Catégorie")
                    st.bar_chart(chart, color="#d8bd82", height=285)
                st.caption("Cette probabilité est une estimation du modèle, pas une garantie ni une certification gemmologique.")
            except Exception as exc:
                st.error(f"La prédiction n’a pas pu être calculée. Vérifiez la compatibilité des artefacts et des colonnes. ({type(exc).__name__})")

if section == "Prédiction en lot":
    st.markdown('<div class="section-head"><div class="eyebrow">02 / Import structuré</div><h2>Prédiction en lot</h2><p>Chargez un fichier de mesures; les lignes invalides seront isolées avec leur motif de rejet.</p></div>', unsafe_allow_html=True)
    template = pd.DataFrame([{col: (FALLBACK_OPTIONS.get(col, [""])[0] if col in FALLBACK_OPTIONS else DEFAULT_VALUES.get(col, "")) for col in required}])
    st.download_button("Télécharger un modèle CSV", template.to_csv(index=False).encode("utf-8-sig"), "modele_diamonds.csv", "text/csv")
    upload = st.file_uploader("Fichier CSV à prédire", type=["csv"], disabled=not bool(model))
    if upload is not None and model:
        try:
            incoming = pd.read_csv(upload)
            try:
                clean, valid, reasons = validate_frame(incoming, required, options)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.write(f"Lignes valides : **{int(valid.sum())}** sur {len(incoming)} · rejetées : **{int((~valid).sum())}**")
                if (~valid).any():
                    rejected = incoming.loc[~valid].copy()
                    rejected["motif_rejet"] = reasons.loc[~valid]
                    with st.expander("Détail des lignes rejetées"):
                        st.dataframe(rejected, use_container_width=True)
                if valid.any():
                    try:
                        result, _ = predict(clean.loc[valid], model, preprocessor, classes, required)
                        st.dataframe(result, use_container_width=True)
                        st.download_button("Télécharger les prédictions CSV", result.to_csv(index=False).encode("utf-8-sig"), "predictions_diamonds.csv", "text/csv")
                    except Exception as exc:
                        st.error(f"Impossible de traiter les lignes valides avec ces artefacts ({type(exc).__name__}).")
        except Exception as exc:
            st.error(f"Lecture CSV impossible. Vérifiez le séparateur et l’encodage du fichier ({type(exc).__name__}).")

if section == "Explorer":
    st.markdown('<div class="section-head"><div class="eyebrow">03 / Données source</div><h2>Explorer le jeu local</h2><p>Un aperçu descriptif du CSV configuré, distinct des prédictions calculées par le réseau.</p></div>', unsafe_allow_html=True)
    st.caption(f"Source exploratoire : `{Path(csv_path).expanduser()}`. Ces graphiques décrivent le CSV et ne sont pas les sorties du modèle.")
    @st.cache_data(show_spinner=False)
    def load_csv(path: str):
        return pd.read_csv(path)
    local_csv = Path(csv_path).expanduser()
    if not local_csv.is_file():
        st.info("CSV d’exploration indisponible. Configurez le chemin dans la barre latérale; les prédictions utilisent les artefacts sauvegardés.")
    else:
        try:
            data = load_csv(str(local_csv.resolve()))
            st.metric("Lignes", f"{len(data):,}")
            if "cut" in data:
                st.markdown("**Répartition de cut**")
                st.bar_chart(data["cut"].value_counts())
            numeric = [c for c in ["carat", "price", "depth", "table", "x", "y", "z"] if c in data]
            if numeric:
                selected = st.selectbox("Distribution numérique", numeric)
                st.bar_chart(data[selected].dropna().value_counts(bins=30).sort_index())
            st.caption("Les répartitions sont descriptives et ne représentent pas nécessairement les données d’entraînement après séparation.")
        except Exception as exc:
            st.error(f"Lecture du CSV d’exploration impossible ({type(exc).__name__}).")

if section == "Le modèle":
    st.markdown('<div class="section-head"><div class="eyebrow">04 / Transparence</div><h2>Le modèle</h2><p>Architecture, variables et mesures disponibles, avec le contexte de leur évaluation.</p></div>', unsafe_allow_html=True)
    st.write("Le modèle est un réseau de neurones dense à cinq sorties softmax. Les variables catégorielles et numériques sont transformées par le préprocesseur ajusté lors de l’entraînement.")
    if metadata:
        st.markdown("**Variables utilisées**")
        st.write(metadata.get("feature_columns", []))
        st.markdown("**Classes**")
        st.write(metadata.get("classes", []))
        st.markdown("**Configuration**")
        st.json(metadata.get("config", {}))
        metrics = metadata.get("test_metrics")
        if metrics:
            st.markdown("**Métriques finales — jeu de test**")
            st.caption("Scores issus de l’évaluation finale sauvegardée par le notebook.")
            st.json(metrics)
        else:
            st.info("Aucune métrique finale n’est présente dans les métadonnées sauvegardées.")
        st.caption(f"Date/version : {metadata.get('created_at', metadata.get('version', 'non renseignée'))}")
    else:
        st.info("Les métadonnées seront visibles après génération des artefacts par le notebook.")
    st.warning("Les performances dépendent des données d’entraînement et des caractéristiques fournies. Une estimation de catégorie ne remplace pas l’évaluation d’un spécialiste et ne constitue pas une certification gemmologique.")

st.markdown("<div class='footer'>DIAMOND CUT STUDIO <span style='float:right'>Une estimation issue d’un modèle · Ne constitue pas une certification gemmologique</span></div>", unsafe_allow_html=True)
