from __future__ import annotations

import inspect

import streamlit as st

from plant_disease_model import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_TRAIN_DIR,
    load_model,
    open_image,
    predict_image,
)


st.set_page_config(page_title="Plant Disease Identifier", page_icon="🌿", layout="centered")


@st.cache_resource
def get_model():
    return load_model(
        model_path=DEFAULT_MODEL_PATH,
        train_dir=DEFAULT_TRAIN_DIR,
        labels_path=DEFAULT_LABELS_PATH,
    )


st.title("Plant Disease Identifier")
st.write("Upload a leaf image and the model will predict the disease class trained from the Kaggle notebook.")

model_missing = not DEFAULT_MODEL_PATH.exists()
if model_missing:
    st.warning(
        f"Model file not found at `{DEFAULT_MODEL_PATH}`. Save the notebook model as that file first, then rerun the app."
    )

uploaded_file = st.file_uploader("Choose a leaf image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded_file is not None and not model_missing:
    image = open_image(uploaded_file)
    image_params = inspect.signature(st.image).parameters
    if "use_container_width" in image_params:
        st.image(image, caption="Uploaded image", use_container_width=True)
    else:
        st.image(image, caption="Uploaded image", use_column_width=True)

    model, class_names, device = get_model()
    predictions = predict_image(image, model, class_names, device=device, top_k=5)

    top_prediction = predictions[0]
    st.subheader("Prediction")
    st.success(f"{top_prediction['label']}  ({top_prediction['probability']:.2%})")

    st.subheader("Top 5 classes")
    for item in predictions:
        st.write(f"- {item['label']}: {item['probability']:.2%}")

st.caption("Model architecture: ResNet9 from the Kaggle notebook. Inference uses 256x256 resize + ToTensor.")
