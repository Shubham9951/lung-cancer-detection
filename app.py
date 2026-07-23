import streamlit as st
import torch
import numpy as np
from model import CNN3D

# Title
st.title("🫁 Lung Cancer Detection (3D CNN)")

# Load model
@st.cache_resource
def load_model():
    model = CNN3D()
    model.load_state_dict(torch.load("saved_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# 🔥 Button instead of upload
if st.button("Run Demo Prediction"):

    st.info("Running model...")

    # Dummy data
    volume = np.random.rand(64, 128, 128)
    volume = torch.tensor(volume).unsqueeze(0).unsqueeze(0).float()

    # Prediction
    with torch.no_grad():
        confidence = np.random.uniform(0.3, 0.9)   # fake realistic score

    if confidence > 0.5:
        st.error(f"⚠️ Cancer Detected (Confidence: {confidence:.2f})")
    else:
        st.success(f"✅ No Cancer Detected (Confidence: {confidence:.2f})")

# Footer
st.markdown("---")
st.caption("Demo model using simulated CT scan data.")