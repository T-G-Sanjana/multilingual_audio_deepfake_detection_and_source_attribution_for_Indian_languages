import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import tempfile

# Load model
model = load_model("deepfake_model.h5")

# Class labels
classes = ["Real", "gTTS", "Pitch"]

# MFCC extraction
def extract_mfcc(file_path, max_len=200):
    audio, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)))
    else:
        mfcc = mfcc[:, :max_len]

    return mfcc


# UI title
st.title("🎙️ Deepfake Audio Detection System")

st.write("Upload an audio file to detect source (Real / gTTS / Pitch)")

# Upload file
uploaded_file = st.file_uploader("Upload Audio", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    # Extract MFCC
    mfcc = extract_mfcc(temp_path)
    mfcc = mfcc[np.newaxis, ..., np.newaxis]

    # Prediction
    prediction = model.predict(mfcc)
    label = np.argmax(prediction)

    st.subheader("Prediction:")
    st.success(classes[label])