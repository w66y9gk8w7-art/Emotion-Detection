import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from model.predict import inference

st.set_page_config(page_title="Emotion Detection", page_icon="🙂")
st.title("Face Emotion Detection")
st.write("Upload a photo or take one with your webcam.")

source = st.radio("Image source", ["Upload image", "Webcam"], horizontal=True)
if source == "Upload image":
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a picture")

if file is not None:
    try:
        # Respect phone photo rotation and drop any alpha channel
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except OSError:
        st.error("This file could not be read as an image.")
        st.stop()
    image.thumbnail((1280, 1280))
    rgb = np.array(image)

    with st.spinner("Analyzing..."):
        results = inference(rgb)

    if not results:
        st.warning("No face detected. Try a clear, front-facing photo with good light.")
        st.image(rgb, use_container_width=True)
        st.stop()

    annotated = rgb.copy()
    thickness = max(2, rgb.shape[1] // 300)
    for i, r in enumerate(results, 1):
        x, y, w, h = r["box"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), thickness)
        cv2.putText(annotated, f"{i}. {r['label']} {r['confidence']:.0%}",
                    (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, rgb.shape[1] / 1000), (0, 200, 0), thickness)
    st.image(annotated, use_container_width=True)

    for i, r in enumerate(results, 1):
        st.subheader(f"Face {i}: {r['label']} ({r['confidence']:.0%})")
        st.bar_chart(pd.Series(r["probabilities"], name="probability"))
