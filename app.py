import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
from sklearn.cluster import KMeans
from collections import Counter

st.set_page_config(
    page_title="Deteksi & Clustering Biji Kopi Arabika",
    page_icon="☕",
    layout="centered"
)

st.title("Deteksi & Clustering Biji Kopi Arabika")
st.write("Model YOLO mendeteksi setiap biji kopi, lalu algoritma K-Means mengelompokkannya otomatis berdasarkan karakteristik warna/fitur.")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)
n_clusters = st.sidebar.selectbox("Jumlah Cluster", [2, 3], index=0)

uploaded_file = st.file_uploader("Pilih gambar biji kopi...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    img_draw = img_np.copy()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)

    with st.spinner("Mendeteksi dan mengelompokkan biji kopi..."):
        results = model.predict(source=img_np, conf=conf_threshold)
        res = results[0]
        boxes = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes is not None else []

        features = []
        valid_boxes = []

        # 1. Crop tiap biji kopi & ambil fitur warna rata-rata (RGB & HSV)
        for box in boxes:
            x1, y1, x2, y2 = box
            crop = img_np[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            crop_hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
            mean_rgb = crop.mean(axis=(0, 1))
            mean_hsv = crop_hsv.mean(axis=(0, 1))
            features.append(np.concatenate([mean_rgb, mean_hsv]))
            valid_boxes.append((x1, y1, x2, y2))

        if len(valid_boxes) >= n_clusters:
            # 2. Jalankan K-Means Clustering
            features_np = np.array(features)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features_np)

            # Urutkan cluster berdasarkan tingkat kecerahan (V di HSV)
            # Biasanya biji yang lebih gelap/hitam atau terlalu pucat terpisah rapi
            cluster_brightness = [
                features_np[labels == i][:, 5].mean() for i in range(n_clusters)
            ]
            sorted_idx = np.argsort(cluster_brightness)
            label_map = {old: new for new, old in enumerate(sorted_idx)}
            mapped_labels = [label_map[l] for l in labels]

            # Nama & warna kotak per cluster
            if n_clusters == 2:
                names = {0: "Cluster 1 (Gelap/Kurang Bagus)", 1: "Cluster 2 (Cerah/Bagus)"}
                colors = {0: (255, 60, 60), 1: (0, 200, 100)}
            else:
                names = {
                    0: "Cluster 1 (Kurang bagus)",
                    1: "Cluster 2 (Sedang)",
                    2: "Cluster 3 (Bagus)"
                }
                colors = {0: (255, 60, 60), 1: (255, 190, 0), 2: (0, 200, 100)}

            # 3. Gambar kotak hasil deteksi & cluster
            for (x1, y1, x2, y2), lbl in zip(valid_boxes, mapped_labels):
                color = colors[lbl]
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img_draw,
                    f"C{lbl+1}",
                    (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            with col2:
                st.subheader("Hasil Deteksi & Cluster")
                st.image(img_draw, use_container_width=True)

            counts = Counter(mapped_labels)
            total = len(mapped_labels)
            st.subheader("Ringkasan Hasil Clustering")
            st.write(f"**Total biji terdeteksi:** {total}")
            for i in range(n_clusters):
                qty = counts.get(i, 0)
                st.write(f"- **{names[i]}**: {qty} biji ({(qty/total)*100:.1f}%)")
        else:
            with col2:
                st.subheader("Hasil Deteksi")
                st.image(res.plot()[:, :, ::-1], use_container_width=True)
            st.warning(f"Biji terdeteksi ({len(valid_boxes)}) kurang dari jumlah cluster ({n_clusters}). Coba turunkan Confidence Threshold.")
