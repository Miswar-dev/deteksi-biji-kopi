import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
from collections import Counter

st.set_page_config(
    page_title="Deteksi Biji Kopi Arabika",
    page_icon="☕",
    layout="centered"
)

st.title("Deteksi Biji Kopi Arabika")
st.write("Unggah foto biji kopi untuk mendeteksi biji kopi secara otomatis menggunakan YOLO.")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

uploaded_file = st.file_uploader("Pilih gambar biji kopi...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)

    with st.spinner("Mendeteksi biji kopi..."):
        results = model.predict(source=np.array(image), conf=conf_threshold)
        res = results[0]
        plotted_img = res.plot()[:, :, ::-1]

    with col2:
        st.subheader("Hasil Deteksi")
        st.image(plotted_img, use_container_width=True)

    class_ids = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else []
    names = model.names
    counts = Counter([names[i] for i in class_ids])

    st.subheader("Ringkasan Hasil Deteksi")
    if counts:
        total = sum(counts.values())
        st.write(f"**Total biji terdeteksi:** {total}")
        for label, qty in counts.items():
            st.write(f"- **{label}**: {qty} biji ({(qty/total)*100:.1f}%)")
    else:
        st.warning("Tidak ada biji kopi yang terdeteksi. Coba turunkan Confidence Threshold di sidebar.")
