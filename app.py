import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Chest X-Ray Analyzer",
    page_icon="🫁",
    layout="centered"
)

@st.cache_resource
def load_xray_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(150, 150, 3)),
        tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.load_weights('model/weights.h5')
    return model

model = load_xray_model()

st.title("🫁 Chest X-Ray Analyzer")
st.subheader("Pneumonia Detection using Deep Learning")
st.markdown("---")
st.write("Upload a chest X-ray image and the model will predict whether it shows **Pneumonia** or is **Normal**.")

uploaded_file = st.file_uploader(
    "Choose an X-ray image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Uploaded X-Ray", use_column_width=True)
    st.markdown("---")

    img_resized = img.resize((150, 150))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with st.spinner("Analyzing X-Ray... Please wait ⏳"):
        prediction = model.predict(img_array)
        confidence = prediction[0][0]

    st.markdown("## 🔍 Result")

    if confidence > 0.5:
        st.error("🚨 **PNEUMONIA DETECTED**")
        st.write(f"Confidence: **{confidence * 100:.2f}%** that this is Pneumonia")
    else:
        st.success("✅ **NORMAL**")
        st.write(f"Confidence: **{(1 - confidence) * 100:.2f}%** that this is Normal")

    st.markdown("### 📊 Confidence Score")
    st.progress(float(confidence) if confidence > 0.5 else float(1 - confidence))

    st.markdown("---")
    st.warning("⚠️ This tool is for educational purposes only. Always consult a medical professional for diagnosis.")