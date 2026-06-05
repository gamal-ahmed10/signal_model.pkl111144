import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
from scipy.fft import fft

st.set_page_config(page_title="RF Signal Classifier", page_icon="📡", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
h1, h2, h3 {
    font-family: 'Space Mono', monospace !important;
}
.main { background: #0a0a0f; }
.stApp { background: #0a0a0f; color: #e0e0e0; }

.result-card {
    background: #111118;
    border: 1px solid #2a2a3a;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 3rem;
    font-weight: 700;
    letter-spacing: 4px;
}
.AM-color { color: #4fc3f7; }
.FM-color { color: #81c784; }
.BPSK-color { color: #ffb74d; }
.QPSK-color { color: #f06292; }

.feature-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 1rem 0;
}
.feature-item {
    background: #111118;
    border: 1px solid #2a2a3a;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
}
.feature-val { font-family: 'Space Mono', monospace; font-size: 14px; color: #e0e0e0; }
.feature-lbl { font-size: 11px; color: #666; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open("signal_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

fs = 1000
t = np.linspace(0, 1, fs, endpoint=False)

def generate_signal(sig_type, cf, mf, mi, noise_level):
    noise = np.random.randn(len(t)) * noise_level
    if sig_type == "AM":
        carrier = np.cos(2 * np.pi * cf * t)
        message = np.cos(2 * np.pi * mf * t)
        return (1 + 0.5 * message) * carrier + noise
    elif sig_type == "FM":
        message = np.sin(2 * np.pi * mf * t)
        return np.cos(2 * np.pi * cf * t + mi * message) + noise
    elif sig_type == "BPSK":
        bits = np.random.randint(0, 2, 10)
        spb = fs // len(bits)
        sig = []
        for bit in bits:
            phase = 0 if bit == 1 else np.pi
            bt = np.arange(spb) / fs
            sig.extend(np.cos(2 * np.pi * cf * bt + phase))
        sig = np.array(sig[:fs])
        return sig + noise
    elif sig_type == "QPSK":
        symbols = np.random.choice([0, np.pi/2, np.pi, 3*np.pi/2], size=10)
        spb = fs // len(symbols)
        sig = []
        for phase in symbols:
            bt = np.arange(spb) / fs
            sig.extend(np.cos(2 * np.pi * cf * bt + phase))
        sig = np.array(sig[:fs])
        return sig + noise

def extract_features(sig):
    mean_val = np.mean(sig)
    std_val = np.std(sig)
    max_val = np.max(sig)
    min_val = np.min(sig)
    rms_val = np.sqrt(np.mean(sig**2))
    fft_vals = np.abs(fft(sig))[:len(sig)//2]
    fft_peak = np.max(fft_vals)
    fft_mean = np.mean(fft_vals)
    fft_std = np.std(fft_vals)
    dominant_freq = np.argmax(fft_vals)
    return [mean_val, std_val, max_val, min_val, rms_val, fft_peak, fft_mean, fft_std, dominant_freq]

# --- UI ---
st.markdown("# 📡 RF Signal Classifier")
st.markdown("موديل AI بيصنف إشارات راديو — AM / FM / BPSK / QPSK")
st.markdown("---")

col1, col2 = st.columns([1, 2])

with col1:
    sig_type = st.selectbox("نوع الإشارة", ["AM", "FM", "BPSK", "QPSK"])
    cf = st.slider("Carrier Freq (Hz)", 50, 200, 100)
    mf = st.slider("Mod Freq (Hz)", 1, 50, 10)
    mi = st.slider("Mod Index", 1, 10, 5)
    noise = st.slider("Noise Level", 0.0, 1.0, 0.0, 0.1)
    classify_btn = st.button("صنف الإشارة ▶", use_container_width=True)

sig = generate_signal(sig_type, cf, mf, mi, noise)
features = extract_features(sig)

with col2:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 5))
    fig.patch.set_facecolor('#0a0a0f')

    colors = {"AM": "#4fc3f7", "FM": "#81c784", "BPSK": "#ffb74d", "QPSK": "#f06292"}
    c = colors[sig_type]

    ax1.set_facecolor('#111118')
    ax1.plot(t[:300], sig[:300], color=c, linewidth=1.2)
    ax1.set_title("Time Domain", color='#888', fontsize=10, pad=6)
    ax1.tick_params(colors='#555')
    for spine in ax1.spines.values():
        spine.set_edgecolor('#2a2a3a')

    fft_vals = np.abs(fft(sig))[:fs//2]
    freqs = np.linspace(0, fs//2, len(fft_vals))
    ax2.set_facecolor('#111118')
    ax2.plot(freqs[:200], fft_vals[:200], color=c, linewidth=1.2)
    ax2.set_title("Frequency Domain (FFT)", color='#888', fontsize=10, pad=6)
    ax2.tick_params(colors='#555')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#2a2a3a')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

if classify_btn:
    prediction = model.predict([features])[0]
    try:
        proba = model.predict_proba([features])[0]
        classes = model.classes_
    except:
        proba = None

    color_map = {"AM": "#4fc3f7", "FM": "#81c784", "BPSK": "#ffb74d", "QPSK": "#f06292"}
    correct = prediction == sig_type

    st.markdown(f"""
    <div class="result-card">
        <div style="font-size:13px;color:#666;margin-bottom:8px;letter-spacing:2px;">PREDICTED SIGNAL</div>
        <div class="result-label" style="color:{color_map.get(prediction,'#fff')}">{prediction}</div>
        <div style="margin-top:12px;font-size:14px;color:{'#81c784' if correct else '#f06292'}">
            {'✓ تصنيف صح!' if correct else '✗ الموديل اتخدع بالـ noise'}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if proba is not None:
        st.markdown("#### Confidence")
        for cls, prob in sorted(zip(classes, proba), key=lambda x: -x[1]):
            st.markdown(f"**{cls}**")
            st.progress(float(prob), text=f"{prob*100:.1f}%")

st.markdown("---")
st.markdown("#### الـ Features")
feat_names = ["Mean", "Std", "Max", "Min", "RMS", "FFT Peak", "FFT Mean", "FFT Std", "Dom Freq"]
cols = st.columns(3)
for i, (name, val) in enumerate(zip(feat_names, features)):
    with cols[i % 3]:
        st.metric(name, f"{val:.3f}" if i < 8 else f"{int(val)} Hz")
