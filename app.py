import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="CNN Image Classifier", page_icon="🖼️", layout="centered")

CLASS_NAMES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

st.title("CNN Image Classification")
st.write("Upload an image and the trained CNN model will try to identify it.")
st.caption("This project uses the CIFAR-10 dataset. The model works best with small, clear images of its 10 categories.")

@st.cache_resource
def load_cnn():
    return tf.keras.models.load_model("models/cnn_model.keras")

if not os.path.exists("models/cnn_model.keras"):
    st.warning("The trained model is not here yet. First run: python -m src.train")
    st.stop()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Your uploaded image", use_container_width=True)

    if st.button("Classify image"):
        with st.spinner("Checking the image..."):
            resized = image.resize((32, 32))
            image_array = np.array(resized, dtype="float32") / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            model = load_cnn()
            scores = model.predict(image_array, verbose=0)[0]
            best_index = int(np.argmax(scores))

        st.success(f"Prediction: {CLASS_NAMES[best_index]}")
        st.write(f"Model confidence: **{scores[best_index] * 100:.1f}%**")

        st.subheader("Scores for all categories")
        for name, score in zip(CLASS_NAMES, scores):
            st.write(f"{name}: {score * 100:.1f}%")
            st.progress(float(score))
