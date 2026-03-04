import streamlit as st
import cv2
import numpy as np
import pickle
from PIL import Image

# Page Config
st.set_page_config(page_title="Blood Group Detector", page_icon="🩸")

# Load Model
model = pickle.load(open("model.pkl", "rb"))

st.title("🩸 Fingerprint Based Blood Group Detection")
st.markdown("Upload a fingerprint image to predict blood group.")

uploaded_file = st.file_uploader("Choose a Fingerprint Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)

    img = np.array(image)
    img = cv2.resize(img, (100, 100))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.flatten().reshape(1, -1)

    prediction = model.predict(img)

    with col2:
        st.success(f"🩸 Predicted Blood Group: {prediction[0]}")
        st.info("Model Type: K-Nearest Neighbors (KNN)")
        