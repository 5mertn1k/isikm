import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

st.set_page_config(
    page_title="Распознавание породы кошки",
    page_icon="🐱",
    layout="centered"
)

st.title("🐱 Интеллектуальная система распознавания породы кошки")
st.write(
    "Загрузите изображение кошки, и нейросетевая модель определит наиболее вероятную породу."
)

@st.cache_resource
def load_ai_model():
    return tf.keras.models.load_model("model/cat_model.keras")


@st.cache_data
def load_class_names():
    with open("model/class_names.txt", "r", encoding="utf-8") as file:
        return [line.strip() for line in file.readlines()]

model = load_ai_model()
class_names = load_class_names()

uploaded_file = st.file_uploader(
    "Загрузите фото кошки",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Загруженное изображение", use_container_width=True)

    img = image.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index] * 100
    predicted_class = class_names[predicted_index]

    st.subheader("Результат распознавания")

    st.success(f"Предполагаемая порода: {predicted_class}")
    st.write(f"Уверенность модели: {confidence:.2f}%")

    st.subheader("Топ-3 вероятных варианта")

    top_3_indices = predictions[0].argsort()[-3:][::-1]

    for index in top_3_indices:
        breed = class_names[index]
        probability = predictions[0][index] * 100
        st.write(f"{breed}: {probability:.2f}%")