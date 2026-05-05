import streamlit as st
import numpy as np
import pandas as pd
import mne
import joblib
import json
import tempfile

# ----------------------------
# PAGE SETUP
# ----------------------------
st.set_page_config(page_title="Sleep Aging Index (SAI)", layout="centered")
st.title("Sleep Aging Index Predictor")
st.write("Upload a hypnogram (.edf) to compute SAI instantly.")

# ----------------------------
# LOAD MODEL + FEATURES
# ----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("sai_model.pkl")
    return model

@st.cache_data
def load_features():
    with open("feature_cols.json", "r") as f:
        return json.load(f)

model = load_model()
feature_cols = load_features()

# ----------------------------
# FEATURE ENGINEERING
# ----------------------------
def extract_sequence(file_path):
    annotations = mne.read_annotations(file_path)

    mapping = {
        'Sleep stage W': 'W',
        'Sleep stage 1': 'N1',
        'Sleep stage 2': 'N2',
        'Sleep stage 3': 'N3',
        'Sleep stage 4': 'N3',
        'Sleep stage R': 'REM'
    }

    return [mapping[a] for a in annotations.description if a in mapping]


def compute_features(seq):

    # transition matrix
    states = ['W', 'N1', 'N2', 'N3', 'REM']
    idx = {s: i for i, s in enumerate(states)}

    P = np.zeros((5, 5))
    for i in range(len(seq) - 1):
        P[idx[seq[i]], idx[seq[i + 1]]] += 1

    row_sum = P.sum(axis=1, keepdims=True)
    P = np.divide(P, row_sum, where=row_sum != 0)

    # stability
    stability = np.mean([
        np.trace(P),
        np.mean([np.max(r) for r in P if r.sum() > 0])
    ])

    # fragmentation
    fragmentation = sum(seq[i] != seq[i + 1] for i in range(len(seq) - 1)) / len(seq)

    # organization
    valid = {
        ('N1', 'N2'), ('N2', 'N3'), ('N3', 'N2'),
        ('N2', 'REM'), ('REM', 'N2'), ('W', 'N1')
    }

    total, good = 0, 0
    for i in range(5):
        for j in range(5):
            if P[i][j] > 0:
                total += P[i][j]
                if (states[i], states[j]) in valid:
                    good += P[i][j]

    organization = good / total if total > 0 else 0

    # stage proportions
    c = pd.Series(seq).value_counts(normalize=True)

    return {
        "stability": stability,
        "fragmentation": fragmentation,
        "organization": organization,
        "W_pct": c.get("W", 0),
        "N1_pct": c.get("N1", 0),
        "N2_pct": c.get("N2", 0),
        "N3_pct": c.get("N3", 0),
        "REM_pct": c.get("REM", 0)
    }


# ----------------------------
# UPLOAD FILE
# ----------------------------
uploaded_file = st.file_uploader("Upload Hypnogram (.edf)", type=["edf"])

if uploaded_file is not None:

    # save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    st.success("File uploaded successfully!")

    # extract sequence
    seq = extract_sequence(file_path)

    if len(seq) < 10:
        st.error("Not enough sleep data in file.")
        st.stop()

    # compute features
    feat_dict = compute_features(seq)

    X = pd.DataFrame([feat_dict])[feature_cols]

    # prediction
    sai = model.predict_proba(X)[0][1]

    # ----------------------------
    # OUTPUT
    # ----------------------------
    st.subheader("🧠 Sleep Aging Index (SAI)")
    st.metric("SAI Score", f"{sai:.3f}")

    if sai < 0.3:
        interpretation = "Your sleep pattern strongly resembles that of younger individuals, with more stable and less fragmented sleep."
    elif sai < 0.5:
        interpretation = "Your sleep pattern is closer to a younger profile, though some mild fragmentation or variation may be present."
    elif sai < 0.7:
        interpretation = "Your sleep pattern shows characteristics associated with aging, such as increased fragmentation or reduced stability."
    else:
        interpretation = "Your sleep pattern strongly resembles that of older individuals, with more fragmented and less organized sleep."

    st.write(interpretation)

    if sai > 0.5:
        st.warning("Higher likelihood of older sleep profile")
    else:
        st.success("Younger sleep profile pattern")

    st.write("### 💤 What your sleep patterns mean")

    st.write("Below is a simple explanation of your sleep patterns based on your uploaded hypnogram.")

    def explain_feature(name, value):
        if name == "stability":
            if value > 0.7:
                return "🟢 Your sleep stays stable and uninterrupted.", "good"
            elif value > 0.5:
                return "🟡 Your sleep is fairly stable but has some shifts.", "mid"
            else:
                return "🔴 Your sleep changes stages often, suggesting disruption.", "bad"

        elif name == "fragmentation":
            if value < 0.2:
                return "🟢 Your sleep is continuous with minimal interruptions.", "good"
            elif value < 0.4:
                return "🟡 Your sleep has some interruptions.", "mid"
            else:
                return "🔴 Your sleep is frequently interrupted.", "bad"

        elif name == "organization":
            if value > 0.6:
                return "🟢 Your sleep follows a healthy progression.", "good"
            elif value > 0.4:
                return "🟡 Your sleep is somewhat organized.", "mid"
            else:
                return "🔴 Your sleep pattern is irregular.", "bad"

        elif name == "W_pct":
            return f"🔵 {value*100:.1f}% of the night.", "neutral"
        elif name == "N1_pct":
            return f"🟣 {value*100:.1f}% of the night.", "neutral"
        elif name == "N2_pct":
            return f"🟢 {value*100:.1f}% of the night.", "neutral"
        elif name == "N3_pct":
            return f"🌙 {value*100:.1f}% of the night.", "neutral"
        elif name == "REM_pct":
            return f"🧠 {value*100:.1f}% of the night.", "neutral"

        return "", "neutral"

    # ----------------------------
    # LAYOUT (LEFT vs RIGHT)
    # ----------------------------
    labels = {
        "stability": "Stability",
        "fragmentation": "Fragmentation",
        "organization": "Organization",
        "W_pct": "Awake",
        "N1_pct": "Light Sleep",
        "N2_pct": "Core Sleep",
        "N3_pct": "Deep Sleep (Physical Recovery)",
        "REM_pct": "REM Sleep (Memory & Mental Recovery)"
    }
    left_col, right_col = st.columns(2)

    # LEFT - core metrics
    left_features = ["stability", "fragmentation", "organization"]

    # RIGHT - stages
    right_features = ["W_pct", "N1_pct", "N2_pct", "N3_pct", "REM_pct"]


    # LEFT COLUMN
    with left_col:
        st.markdown("#### 🧠 Sleep Quality Metrics")
        for col_name in left_features:
            val = X.iloc[0][col_name]
            text, level = explain_feature(col_name, val)

            if level == "good":
                st.success(f"**{labels[col_name]} ({val:.2f})**\n\n{text}")
            elif level == "mid":
                st.warning(f"**{labels[col_name]} ({val:.2f})**\n\n{text}")
            else:
                st.error(f"**{labels[col_name]} ({val:.2f})**\n\n{text}")


    # RIGHT COLUMN
    with right_col:
        st.markdown("#### 😴 Sleep Stage Breakdown")
        for col_name in right_features:
            val = X.iloc[0][col_name]
            text, level = explain_feature(col_name, val)

            st.info(f"**{labels[col_name]}**\n\n{text}")
