import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load model
model = load_model("cnn_model.h5")

classes = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Page config
st.set_page_config(page_title="Fashion Classifier", layout="centered")

# Title
st.markdown("<h1 style='text-align: center;'>👗 Fashion MNIST Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image and let the AI guess the outfit!</p>", unsafe_allow_html=True)

st.write("---")

# Upload section
uploaded_file = st.file_uploader("📤 Upload a clothing image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:

    col1, col2 = st.columns(2)

    # Show image
    with col1:
        image = Image.open(uploaded_file).convert('L')
        image = image.resize((28, 28))
        st.image(image, caption="Uploaded Image", width=150)

    # Prediction
    with col2:
        img_array = np.array(image) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        prediction = model.predict(img_array)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.subheader("Prediction")
        st.success(f"{classes[predicted_class]}")

        st.subheader(" Confidence")
        st.progress(int(confidence))
        st.write(f"{confidence:.2f}%")

    st.write("---")

    # Show probabilities
    st.subheader("All Class Probabilities")

    prob_dict = {classes[i]: float(prediction[0][i]) for i in range(10)}
    st.bar_chart(prob_dict)

else:
    st.info("Please upload an image to get started ")