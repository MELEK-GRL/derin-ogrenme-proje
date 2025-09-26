from pathlib import Path
import json, numpy as np
import streamlit as st

ROOT = Path(__file__).parent
KERAS_MODEL = ROOT / "model.keras"
CLASS_NAMES = ROOT / "class_names.json"
XGB_MODEL   = ROOT / "xgboost_model.pkl"
SCHEMA_JSON = ROOT / "feature_schema.json"

def load_class_names():
    if CLASS_NAMES.exists():
        try:
            return json.loads(CLASS_NAMES.read_text())
        except Exception:
            pass
    return ["class_0", "class_1"]

MODE = "keras" if KERAS_MODEL.exists() else ("xgb" if XGB_MODEL.exists() else None)

st.set_page_config(page_title="Akbank Proje", layout="centered")
st.title("Akbank Proje")

if MODE is None:
    st.error("Ne `model.keras` ne de `xgboost_model.pkl` bulundu. Lütfen önce modeli UI klasörüne kaydedin.")
    st.stop()

if MODE == "keras":
    import tensorflow as tf
    from PIL import Image

    IMG_SIZE = (128, 128)
    NORM = 255.0

    @st.cache_resource
    def load_keras():
        return tf.keras.models.load_model(KERAS_MODEL)

    model = load_keras()
    class_names = load_class_names()

    st.subheader("Görüntüden Tahmin")
    up = st.file_uploader("Görsel yükle", type=["jpg","jpeg","png","webp"])
    if up:
        image = Image.open(up).convert("RGB")
        st.image(image, caption="Yüklenen görsel", use_container_width=True)

        x = np.array(image.resize(IMG_SIZE), dtype=np.float32) / NORM
        x = x[None, ...]

        p = model.predict(x)[0]

        if p.shape == () or p.shape == (1,):
            p1 = float(p if p.shape == () else p[0])
            probs = np.array([1 - p1, p1], dtype=float)
        else:
            probs = tf.nn.softmax(p).numpy()

        idx = int(np.argmax(probs))
        label = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        st.success(f"Tahmin: **{label}** · olasılık={probs[idx]:.2f}")

        k = min(3, len(probs))
        topk = np.argsort(-probs)[:k]
        st.write("Top tahminler:",
                 ", ".join(f"{(class_names[i] if i < len(class_names) else f'class_{i}')} ({probs[i]:.2f})"
                           for i in topk))

elif MODE == "xgb":
    import pandas as pd, joblib
    from PIL import Image

    @st.cache_resource
    def load_xgb():
        return joblib.load(XGB_MODEL)

    model = load_xgb()
    schema = {}
    if SCHEMA_JSON.exists():
        try:
            schema = json.loads(SCHEMA_JSON.read_text())
        except Exception:
            schema = {}
    FEATURES = schema.get("features") or []
    TASK     = schema.get("task", "regression")
    CLASS_NAMES = schema.get("class_names")

    tr_labels = {
        "mean_r": "ortalama_r",
        "mean_g": "ortalama_g",
        "mean_b": "ortalama_b",
        "std_r":  "standart_r",
        "std_g":  "std_g",
        "std_b":  "std_b",
    }
    def show_label(k): return tr_labels.get(k, k)

    st.subheader("Görselden Tahmin")
    def img_feats_from_image(image, target_size=(128,128)):
        im  = image.convert("RGB").resize(target_size)
        arr = np.array(im, dtype=np.float32) / 255.0
        mean = arr.mean(axis=(0,1)); std = arr.std(axis=(0,1))
        feats_map = {
            "mean_r": float(mean[0]), "mean_g": float(mean[1]), "mean_b": float(mean[2]),
            "std_r":  float(std[0]),  "std_g":  float(std[1]),  "std_b":  float(std[2]),
        }
        if FEATURES:
            return np.array([feats_map[f] for f in FEATURES], dtype=np.float32).reshape(1, -1), feats_map
        order = ["mean_r","mean_g","mean_b","std_r","std_g","std_b"]
        return np.array([feats_map[k] for k in order], dtype=np.float32).reshape(1, -1), feats_map

    up_img = st.file_uploader("Resim yükle", type=["jpg","jpeg","png","webp"], key="xgb_img")
    if up_img:
        image = Image.open(up_img)
        st.image(image, caption="Yüklenen görsel", use_container_width=True)
        feats, fmap = img_feats_from_image(image)
        pred = model.predict(feats)[0]

        if TASK == "classification":
            idx = int(pred)
            label = CLASS_NAMES[idx] if (CLASS_NAMES and idx < len(CLASS_NAMES)) else str(idx)
            st.success(f"Tahmin: **{label}**")
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(feats)[0]
                if CLASS_NAMES:
                    st.write({CLASS_NAMES[i]: float(proba[i]) for i in range(len(proba))})
                else:
                    st.write({f"class_{i}": float(p) for i, p in enumerate(proba)})
        else:
            st.success(f"Tahmin: **{float(pred):.4f}**")

        with st.expander("Çıkarılan özellikler"):
            if FEATURES:
                st.json({show_label(k): float(fmap[k]) for k in FEATURES})
            else:
                st.json(fmap)

    st.divider()

    st.subheader("Tahmin")
    row = {}
    cols = st.columns(2)
    if FEATURES:
        for i, f in enumerate(FEATURES):
            with cols[i % 2]:
                row[f] = st.number_input(show_label(f), value=0.0, step=0.1, format="%.4f")
        if st.button("Tahmin Et"):
            X = pd.DataFrame([row])
            pred = model.predict(X)[0]
            if TASK == "classification":
                label_idx = int(round(pred))
                label = CLASS_NAMES[label_idx] if (CLASS_NAMES and label_idx < len(CLASS_NAMES)) else str(label_idx)
                st.success(f"Sonuç: **{label}**")
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[0]
                    if CLASS_NAMES:
                        st.write({CLASS_NAMES[i]: float(proba[i]) for i in range(len(proba))})
                    else:
                        st.write({f"class_{i}": float(p) for i, p in enumerate(proba)})
            else:
                st.success(f"Tahmin: **{float(pred):.4f}**")
    else:
        st.info("`feature_schema.json` bulunamadı.")
