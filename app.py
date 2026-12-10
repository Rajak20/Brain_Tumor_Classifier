import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from pathlib import Path

# IMPORTANT: Confirm this order matches the class_indices used while training.
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

MODEL_PATH = Path(__file__).parent / "best_brain_tumor_model.keras"
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="NeuroScan | Brain MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#080d18; --panel:#101a2b; --muted:#91a1b9; --cyan:#55e6d0; --violet:#9b8cff; }
.stApp { background: radial-gradient(ellipse at 10% 0%, #182a49 0%, #080d18 45%); color:#edf4ff; font-family:'Manrope',sans-serif; }
.block-container { max-width:1200px; padding-top:2rem; padding-bottom:4rem; }
[data-testid="stHeader"] { background:transparent; }
.hero { padding:28px 0 22px; }
.eyebrow { color:var(--cyan); letter-spacing:3px; font:500 11px 'DM Mono'; text-transform:uppercase; }
.hero h1 { font-size:clamp(2.2rem,5vw,4.2rem); line-height:1.03; margin:12px 0; font-weight:800; letter-spacing:-2px; }
.gradient { background:linear-gradient(90deg,#fff 10%,#65e8d6 55%,#a99cff); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.sub { color:#a7b6cc; max-width:680px; font-size:1rem; line-height:1.7; }
.panel { background:linear-gradient(145deg,rgba(20,34,55,.94),rgba(12,20,35,.94)); border:1px solid rgba(133,164,207,.17); border-radius:22px; padding:24px; box-shadow:0 18px 55px rgba(0,0,0,.18); }
.panel-title { font-size:1.05rem; font-weight:800; margin-bottom:5px; }
.muted { color:var(--muted); font-size:.88rem; line-height:1.6; }
.metric { background:#0b1424; border:1px solid #253650; border-radius:16px; padding:17px; }
.metric-label { color:#91a1b9; font:11px 'DM Mono'; text-transform:uppercase; letter-spacing:1.3px; }
.metric-value { font-size:1.5rem; font-weight:800; margin-top:7px; }
.result-name { font-size:2rem; font-weight:800; letter-spacing:-.8px; margin:4px 0; }
.pill { display:inline-block; padding:6px 11px; border-radius:30px; background:rgba(85,230,208,.12); color:#75f0dc; border:1px solid rgba(85,230,208,.28); font:11px 'DM Mono'; letter-spacing:1px; }
div.stButton > button { border:0; border-radius:12px; padding: .8rem 1.2rem; font-weight:800; color:#06131b; background:linear-gradient(100deg,#55e6d0,#a99cff); width:100%; }
div.stButton > button:hover { border:0; color:#06131b; filter:brightness(1.08); }
[data-testid="stFileUploader"] { background:#0b1424; border:1px dashed #46617f; border-radius:16px; padding:16px; }
hr { border-color:rgba(133,164,207,.16); }
footer { visibility:hidden; }
.small-note { color:#8091aa; font-size:.78rem; line-height:1.55; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the neural network…")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def preprocess(image: Image.Image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)

st.markdown("""
<div class="hero">
  <div class="eyebrow">NEUROSCAN / COMPUTER VISION LAB</div>
  <h1><span class="gradient">See beyond</span><br>the scan.</h1>
  <p class="sub">An AI-powered brain MRI image classification interface. Upload an MRI image to explore the model's predicted category and its class probability distribution.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.05, .95], gap="large")
with left:
    st.markdown('<div class="panel"><div class="panel-title">01 / Upload MRI scan</div><div class="muted">Choose a clear brain MRI image in JPG, JPEG, or PNG format.</div><br>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Drop your scan here", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if uploaded:
        try:
            image = Image.open(uploaded)
            st.image(image, caption="Uploaded MRI image", use_container_width=True)
        except Exception:
            st.error("This image could not be opened. Please upload a valid JPG or PNG.")
            image = None
    else:
        image = None
        st.markdown('<div style="padding:35px 10px;text-align:center;color:#71839e"><div style="font-size:42px">◎</div><b>Awaiting image input</b><br><span class="small-note">Your scan preview will appear here.</span></div>', unsafe_allow_html=True)
    run = st.button("Analyze MRI  →", disabled=image is None)
    st.markdown('<p class="small-note">Supported input: RGB image · Model input: 224 × 224 pixels</p></div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel"><div class="panel-title">02 / Prediction intelligence</div><div class="muted">Your model output will be visualized here.</div><br>', unsafe_allow_html=True)
    if run and image is not None:
        try:
            if not MODEL_PATH.exists():
                st.error("Model file not found. Keep best_brain_tumor_model.keras in the same folder as app.py.")
            else:
                model = load_model()
                prediction = np.asarray(model.predict(preprocess(image), verbose=0))[0]
                if prediction.ndim != 1 or len(prediction) != len(CLASS_NAMES):
                    st.error(f"Model returned {len(prediction)} outputs, but {len(CLASS_NAMES)} class labels are configured.")
                else:
                    idx = int(np.argmax(prediction))
                    confidence = float(prediction[idx]) * 100
                    st.markdown('<span class="pill">ANALYSIS COMPLETE</span>', unsafe_allow_html=True)
                    st.markdown(f'<div class="result-name">{CLASS_NAMES[idx]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="muted">Highest model score · <b style="color:#75f0dc">{confidence:.2f}%</b></div><br>', unsafe_allow_html=True)
                    c1, c2 = st.columns(2)
                    c1.markdown(f'<div class="metric"><div class="metric-label">Top class</div><div class="metric-value">{CLASS_NAMES[idx]}</div></div>', unsafe_allow_html=True)
                    c2.markdown(f'<div class="metric"><div class="metric-label">Model score</div><div class="metric-value">{confidence:.1f}%</div></div>', unsafe_allow_html=True)
                    st.markdown("#### Class probability profile")
                    for name, score in sorted(zip(CLASS_NAMES, prediction), key=lambda x: x[1], reverse=True):
                        st.write(f"**{name}** · {float(score)*100:.2f}%")
                        st.progress(float(np.clip(score, 0, 1)))
                    st.caption("Scores are model outputs, not calibrated clinical probabilities.")
        except Exception as e:
            st.error(f"Could not run prediction: {e}")
            st.info("Check that TensorFlow/Keras versions are compatible with the environment used to save the model.")
    else:
        st.markdown('<div style="padding:50px 8px;text-align:center;color:#71839e"><div style="font-size:44px">✳</div><b>Ready for analysis</b><br><span class="small-note">Upload an MRI image, then select Analyze MRI.</span></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
a,b,c = st.columns(3)
with a:
    st.markdown('<div class="metric"><div class="metric-label">Architecture</div><div class="metric-value">EfficientNetB0</div><div class="small-note">Feature extraction backbone</div></div>', unsafe_allow_html=True)
with b:
    st.markdown('<div class="metric"><div class="metric-label">Input resolution</div><div class="metric-value">224 × 224</div><div class="small-note">RGB image tensor</div></div>', unsafe_allow_html=True)
with c:
    st.markdown('<div class="metric"><div class="metric-label">Output layer</div><div class="metric-value">4 classes</div><div class="small-note">Softmax classification head</div></div>', unsafe_allow_html=True)

st.markdown("""
<hr>
<div class="small-note">
<b>Important medical disclaimer:</b> This application is an educational machine-learning demonstration, not a medical device. It cannot diagnose, rule out, or determine treatment for a brain tumor. Predictions may be wrong and must not be used for clinical decisions. Always consult a qualified radiologist or medical professional.
<br><br>NEUROSCAN · Research prototype
</div>
""", unsafe_allow_html=True)
