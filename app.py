import os
import pandas as pd
import streamlit as st
from PIL import Image
import plotly.graph_objects as go

from Inference import HbPredictor, crop_pil, GENDER_LABELS, CATEGORICAL_PREFIXES, CUTOFF_TABLE
import utils

def go_to(page_label):
    st.session_state["nav"] = page_label

st.set_page_config(page_title="HemoScan — Hb% Predictor", page_icon="🩸", layout="wide")
st.markdown(utils.THEME_CSS, unsafe_allow_html=True)

CLASS_STYLE = {
    "Normal":           ("#bfe3b8", "#1e6b2e", "✅"),
    "Mild anaemia":     ("#fdeeb0", "#8a6d00", "🟡"),
    "Moderate anaemia": ("#fad6a5", "#9a5b00", "🟠"),
    "Severe anaemia":   ("#f4b6b6", "#9a1414", "🔴"),
}

# ----------------------------------------------------------------------
# Sidebar: brand + navigation + model path
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<div style='text-align:center'>{utils.logo_html(70)}</div>", unsafe_allow_html=True)
    st.markdown(f"<h2 style='text-align:center;margin:4px 0'>{utils.APP_NAME}</h2>", unsafe_allow_html=True)
    st.caption(utils.APP_TAGLINE)
    st.divider()
    if "nav" not in st.session_state:
        st.session_state.nav = "🔬 Predict"
    page = st.radio("Navigate", ["🏠 Home", "🔬 Predict", "ℹ️ About"], key="nav")
    st.divider()
    ckpt_path = st.text_input("Model checkpoint (.pth)", "models/best_multimodal_EB0_model.pth")
    st.caption("Only the trained model is needed.")


@st.cache_resource(show_spinner="Loading model…")
def load_predictor(ckpt):
    return HbPredictor(ckpt)


def get_predictor():
    if not os.path.isfile(ckpt_path):
        st.error(f"Model not found: `{ckpt_path}`. Fix the path in the sidebar "
                 "(your file is at `models/best_model.pth`).")
        return None
    try:
        return load_predictor(ckpt_path)
    except Exception as e:
        st.error(f"Failed to load the model: {e}")
        return None


# ----------------------------------------------------------------------
# HOME
# ----------------------------------------------------------------------
def page_home():
    st.markdown(
        f"<div class='hs-hero'>{utils.logo_html(86)}"
        f"<h1>{utils.APP_NAME}</h1><p>{utils.APP_TAGLINE}</p></div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        "Estimate **hemoglobin (Hb%)** from a simple **lower-eyelid photograph** combined with "
        "basic patient details, and instantly read the **anaemia class** using cohort-specific cut-offs."
    )
    c1, c2, c3 = st.columns(3)
    cards = [
        ("📷 Upload or sample", "Use a lower-eyelid photo, or try a built-in sample patient."),
        ("🧾 Enter details", "Age, weight, height, and cohort (male / female / pregnant)."),
        ("🩸 Get Hb% + class", "Predicted Hb in g/dL plus Normal / Mild / Moderate / Severe."),
    ]
    for col, (t, d) in zip([c1, c2, c3], cards):
        col.markdown(f"<div class='hs-card'><h4>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)
    st.write("")
    # if st.button("🔬 Start prediction", type="primary"):
    #         st.session_state.nav = "🔬 Predict"
    #         st.rerun()
    st.button("🔬 Start prediction", type="primary", on_click=go_to, args=("🔬 Predict",))
    st.caption("⚕️ Research prototype — not a medical device and not a diagnosis.")


# ----------------------------------------------------------------------
# PREDICT
# ----------------------------------------------------------------------
def opt_index(options, value):
    return options.index(value) if value in options else 0


def page_predict():
    st.header("🔬 Predict Hb% & Anaemia Class")
    predictor = get_predictor()
    if predictor is None:
        return
    if not predictor.norm_loaded:
        st.info("Tip: Age/Weight/Height scaling stats aren't embedded yet. Run "
                "`python upgrade_checkpoint.py` once (or fill NUMERIC_NORM_OVERRIDE in inference.py) "
                "for the most accurate predictions.")

# sample picker (image only — does not touch the detail fields)
    import glob
    sample_imgs = sorted(
        glob.glob("sample/*.jpg") + glob.glob("sample/*.jpeg") + glob.glob("sample/*.png") +
        glob.glob("samples/*.jpg") + glob.glob("samples/*.jpeg") + glob.glob("samples/*.png")
    )
    labels = ["— none —"] + [os.path.basename(p) for p in sample_imgs]
    sample_choice = st.selectbox("Try sample data (optional)", labels)
    sample_img_path = sample_imgs[labels.index(sample_choice) - 1] if sample_choice != "— none —" else None
    tag = "blank"   # keep detail fields stable; sample only changes the image

    col_img, col_form = st.columns([1, 1], gap="large")

    # ----- image -----
    with col_img:
        st.subheader("Image")
        up = st.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"], key=f"up_{tag}")
        src_image = None
        if up is not None:
            src_image = Image.open(up)
        elif sample_img_path:
                    src_image = Image.open(sample_img_path)
                    st.caption(f"Using sample image: {os.path.basename(sample_img_path)}")

        cropped = None
        if src_image is not None:
            cropped = crop_pil(src_image)
            a, b = st.columns(2)
            a.image(src_image, caption="Input", use_container_width=True)
            # b.image(cropped, caption="Auto-cropped (model sees this)", use_container_width=True)
        else:
            st.info("Upload an image or pick a sample above.")

    # ----- demographics -----
    with col_form:
        st.subheader("Patient details")
        d = {}
        age = st.number_input("Age (years)", 1, 100, int(d.get("age", 30)), key=f"age_{tag}")
        c1, c2 = st.columns(2)
        weight = c1.number_input("Body weight (kg)", 1.0, 150.0, float(d.get("body_weight_kg", 55.0)),
                                 step=0.5, key=f"wt_{tag}")
        height = c2.number_input("Height (cm)", 50.0, 220.0, float(d.get("height_cm", 160.0)),
                                 step=0.5, key=f"ht_{tag}")

        g_opts = predictor.options.get("gender", ["M", "F", "P_W"])
        gender = st.selectbox("Gender / cohort", g_opts,
                              index=opt_index(g_opts, d.get("gender", "F")),
                              format_func=lambda v: GENDER_LABELS.get(v, v), key=f"gn_{tag}")

        categorical = {"gender": gender}
        grid = st.columns(2)
        for i, prefix in enumerate([p for p in CATEGORICAL_PREFIXES if p != "gender"]):
            opts = predictor.options.get(prefix, [])
            if not opts:
                continue
            categorical[prefix] = grid[i % 2].selectbox(
                prefix.replace("_", " ").capitalize(), opts,
                index=opt_index(opts, d.get(prefix)), key=f"{prefix}_{tag}")

    st.divider()
    if st.button("🔬 Predict", type="primary", use_container_width=True, disabled=(cropped is None)):
        numeric = {"age": age, "body_weight_kg": weight, "height_cm": height}
        with st.spinner("Running model…"):
            res = predictor.predict(cropped, numeric, categorical)
        show_result(res)


def show_result(res):
    hb, thr, cls = res["hb"], res["threshold"], res["anaemia_class"]
    cohort = GENDER_LABELS.get(res["gender_value"], res["gender_value"])
    bg, fg, emoji = CLASS_STYLE.get(cls, ("#eee", "#333", "ℹ️"))

    st.subheader("Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Hb%", f"{hb:.2f} g/dL")
    m2.metric("Cohort", cohort)
    m3.metric("Anaemia cut-off", f"< {thr:.0f} g/dL")

    st.markdown(
        f"<div class='class-badge' style='background:{bg};color:{fg}'>{emoji} {cls} "
        f"&nbsp;—&nbsp; Hb {hb:.2f} g/dL ({cohort})</div>", unsafe_allow_html=True)
    st.write("")

    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(hb, 2),
        number={"suffix": " g/dL"}, title={"text": "Predicted Hemoglobin"},
        gauge={"axis": {"range": [3, 20]}, "bar": {"color": "#1f4e79"},
               "steps": [{"range": [3, 8], "color": "#f4b6b6"},
                         {"range": [8, 11], "color": "#fad6a5"},
                         {"range": [11, 13], "color": "#fdeeb0"},
                         {"range": [13, 20], "color": "#bfe3b8"}],
               "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.85, "value": thr}}))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # st.markdown("**Cohort cut-off reference** (matching cell highlighted):")
    # table = pd.DataFrame({"Men": {k: v["M"] for k, v in CUTOFF_TABLE.items()},
    #                       "Women": {k: v["F"] for k, v in CUTOFF_TABLE.items()},
    #                       "Women - Pregnant": {k: v["P_W"] for k, v in CUTOFF_TABLE.items()}})
    # hi_col = {"M": "Men", "F": "Women", "P_W": "Women - Pregnant"}.get(res["gender_value"], "Women")
    # sty = table.style.apply(
    #     lambda s: ["background-color:#fff3b0;font-weight:700" if (s.name == cls and c == hi_col) else ""
    #                for c in table.columns], axis=1)
    # st.table(sty)


# ----------------------------------------------------------------------
# ABOUT
# ----------------------------------------------------------------------
def page_about():
    st.header("ℹ️ About HemoScan")
    st.markdown(
        "**Model:** multi-modal EfficientNet-B0 — a lower-eyelid image branch fused with tabular "
        "demographic features, trained to regress hemoglobin (Hb%).\n\n"
        "**Held-out performance:** test R² ≈ 0.28, MAE ≈ 1.24 g/dL (validation R² ≈ 0.34).\n\n"
        "**Anaemia classes** use the cohort-specific cut-offs below."
    )
    table = pd.DataFrame({"Men": {k: v["M"] for k, v in CUTOFF_TABLE.items()},
                          "Women": {k: v["F"] for k, v in CUTOFF_TABLE.items()},
                          "Women - Pregnant": {k: v["P_W"] for k, v in CUTOFF_TABLE.items()}})
    st.table(table)
    st.caption("⚕️ Research prototype — not a medical device and not a diagnosis. "
               "Confirm any clinical decision with a laboratory Hb test.")


# ----------------------------------------------------------------------
PAGES = {"🏠 Home": page_home, "🔬 Predict": page_predict, "ℹ️ About": page_about}
PAGES[page]()