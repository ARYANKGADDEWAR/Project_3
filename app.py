import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from disease_data import disease_info

#------------------------
# Chatbot 
def ai_doctor_response(disease):
    responses = {
        "healthy": "Your crop looks healthy 🌱. Maintain proper watering, sunlight, and soil nutrition.",
        "default": "For this disease: Remove infected leaves, use organic fungicides, and monitor crop daily."
    }

    if "healthy" in disease.lower():
        return responses["healthy"]

    return responses["default"]

# ------------------------
# PAGE CONFIG
# ------------------------
st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="wide"
)

# ------------------------
# CUSTOM CSS
# ------------------------
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    margin-bottom: 15px;
}

.title {
    font-size: 28px;
    font-weight: 700;
    color: #2e7d32;
}

.subtext {
    font-size: 16px;
    color: #555;
}

.metric-box {
    background: linear-gradient(135deg, #43a047, #66bb6a);
    padding: 15px;
    border-radius: 12px;
    color: white;
    text-align: center;
}

.big-result {
    font-size: 22px;
    font-weight: bold;
    color: #1b5e20;
}
</style>
""", unsafe_allow_html=True)
# ------------------------
# MODEL LOADING
# ------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("crop_disease_model.h5")

model = load_model()

# ------------------------
# CLASS LABELS
# ------------------------
CLASS_NAMES = [
'Apple___Apple_scab',
'Apple___Black_rot',
'Apple___Cedar_apple_rust',
'Apple___healthy',
'Blueberry___healthy',
'Cherry_(including_sour)___Powdery_mildew',
'Cherry_(including_sour)___healthy',
'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
'Corn_(maize)___Common_rust_',
'Corn_(maize)___Northern_Leaf_Blight',
'Corn_(maize)___healthy',
'Grape___Black_rot',
'Grape___Esca_(Black_Measles)',
'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
'Grape___healthy',
'Orange___Haunglongbing_(Citrus_greening)',
'Peach___Bacterial_spot',
'Peach___healthy',
'Pepper,_bell___Bacterial_spot',
'Pepper,_bell___healthy',
'Potato___Early_blight',
'Potato___Late_blight',
'Potato___healthy',
'Raspberry___healthy',
'Soybean___healthy',
'Squash___Powdery_mildew',
'Strawberry___Leaf_scorch',
'Strawberry___healthy',
'Tomato___Bacterial_spot',
'Tomato___Early_blight',
'Tomato___Late_blight',
'Tomato___Leaf_Mold',
'Tomato___Septoria_leaf_spot',
'Tomato___Spider_mites Two-spotted_spider_mite',
'Tomato___Target_Spot',
'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
'Tomato___Tomato_mosaic_virus',
'Tomato___healthy'
]

# ------------------------
# SIDEBAR
# ------------------------
st.sidebar.title("🌱 AgriVision AI")
page = st.sidebar.radio("Navigation", ["Home", "Disease Detection", "Analytics", "About"])

# ------------------------
# HOME PAGE
# ------------------------
if page == "Home":
    st.title("🌱 AgriVision AI")

    st.subheader("Smart Agriculture Monitoring & Disease Detection")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Disease Classes", "38")

    with c2:
        st.metric("Training Images", "43,444")

    with c3:
        st.metric("Validation Accuracy", "88.78%")

    st.markdown("---")

    st.info("""
    AgriVision AI helps farmers identify crop diseases
    and receive treatment recommendations instantly.
    """)

# ------------------------
# DISEASE DETECTION
# ------------------------
    st.markdown("---")
    st.subheader("🤖 Ask AI Crop Doctor")

user_query = st.text_input("Ask about your crop disease:")

if user_query:

    if "what should i do" in user_query.lower() or "treatment" in user_query.lower():
        response = ai_doctor_response(disease)

    elif "danger" in user_query.lower():
        response = "Yes, untreated plant diseases can reduce yield significantly. Early detection is important."

    else:
        response = "I can help with treatment, symptoms, or prevention. Try asking: 'What should I do?'"

    st.info(response)
elif page == "Disease Detection":

    st.title("🔍 Disease Detection")

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Leaf", use_container_width=True)

        # ------------------------
        # PREPROCESS IMAGE
        # ------------------------
        with col1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        img = image.resize((224, 224))
        img_array = np.array(img)

        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3]

        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # ------------------------
        # PREDICTION
        # ------------------------
        img = image.resize((224, 224))
        img_array = np.array(img)

        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3]

        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        class_index = np.argmax(prediction)
        confidence = float(np.max(prediction)) * 100

        class_index = min(class_index, len(CLASS_NAMES) - 1)
        disease = CLASS_NAMES[class_index]

        prediction = model.predict(img_array)
        class_index = np.argmax(prediction)
        confidence = float(np.max(prediction)) * 100

        # safety check
        class_index = min(class_index, len(CLASS_NAMES) - 1)
        disease = CLASS_NAMES[class_index]

        # ------------------------
        # RESULTS
        # ------------------------
        with col2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)

            st.markdown("### 🔍 Prediction Result")
            st.markdown(f"<div class='big-result'>{disease.replace('___',' - ')}</div>", unsafe_allow_html=True)

            st.progress(int(confidence))

            st.write(f"**Confidence:** {confidence:.2f}%")

            # Health Score
            if "healthy" in disease.lower():
                health_score = 95
            else:
                health_score = max(20, int(100 - confidence * 0.6))

            st.metric("🌿 Crop Health Score", f"{health_score}/100")

            st.markdown("</div>", unsafe_allow_html=True)

            st.success(f"Detected Disease: {disease.replace('___', ' - ')}")
            st.progress(int(confidence))
            st.write(f"Confidence Score: {confidence:.2f}%")

        # ------------------------
        # HEALTH SCORE
        # ------------------------
        if "healthy" in disease.lower():
            health_score = 95
        else:
            health_score = max(20, int(100 - (confidence * 0.6)))

        st.metric("Crop Health Score", f"{health_score}/100")

        # ------------------------
        # DISEASE INFO
        # ------------------------
        if disease in disease_info:

            info = disease_info[disease]

            st.markdown("---")
            st.subheader("📖 Disease Report")

            st.write("### 🌿 Name")
            st.write(info.get("name", "N/A"))

            st.write("### ⚠ Symptoms")
            for s in info.get("symptoms", []):
                st.write("•", s)

            st.write("### 🦠 Cause")
            st.write(info.get("cause", "N/A"))

            st.write("### 💊 Treatment")
            for t in info.get("treatment", []):
                st.write("•", t)

            st.write("### 🛡 Prevention")
            for p in info.get("prevention", []):
                st.write("•", p)
                
        else:
            st.warning("Disease information not available in database.")

# ------------------------
# ANALYTICS
# ------------------------
elif page == "Analytics":

    st.title("📊 Smart Agriculture Analytics Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Classes", 38)

    with col2:
        st.metric("Training Images", 43444)

    with col3:
        st.metric("Validation Accuracy", "88.78%")

    st.markdown("---")

    # Sample visualization data
    import matplotlib.pyplot as plt

    labels = ["Healthy", "Diseased"]
    values = [12, 26]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_title("Crop Health Distribution")

    st.pyplot(fig)

    # Confidence insight
    st.subheader("📈 Model Confidence Insight")

    conf_data = [70, 75, 80, 85, 88, 90, 92]
    fig2, ax2 = plt.subplots()
    ax2.plot(conf_data)
    ax2.set_title("Model Confidence Trend")

    st.pyplot(fig2)

# ------------------------
# ABOUT
# ------------------------
elif page == "About":

    st.title("ℹ️ About Project")

    st.write("""
AgriVision AI is a Deep Learning based Smart Agriculture Solution.

Features:
- Disease Detection
- Treatment Recommendation
- Prevention Guidance
- Crop Health Monitoring

Built using:
- TensorFlow
- MobileNetV2 / CNN Model
- Streamlit
""")