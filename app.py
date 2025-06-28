import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os

# --- Page Setup (UX/UI View) ---
st.set_page_config(page_title="Floating Solar Abnormality Analysis", layout="wide")
st.title("☀️ Floating Solar Abnormality Analysis")
st.write("Upload a thermal image and the AI will detect potential abnormalities.")

# --- Model Loading (Programmer's View) ---
# Define the path to the model file.
# Place your 'best.pt' file in the same directory as this script or specify the correct path.
MODEL_PATH = 'best.pt'

# Check if the model file exists before trying to load it.
if not os.path.exists(MODEL_PATH):
    st.error(f"Error: Model file not found at: {MODEL_PATH}")
    st.stop()

# Cache the model loading function for better performance.
# The model will be loaded only once, even if the script reruns.
@st.cache_resource
def load_model(path):
    """Loads the YOLO model from the specified path."""
    return YOLO(path)

# Load the model
model = load_model(MODEL_PATH)

# --- User Interface (UX/UI View) ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and display the uploaded image
    image = Image.open(uploaded_file)

    # Create two columns for side-by-side display
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    # Button to trigger the analysis
    if st.button("🚀 Analyze Image"):
        with st.spinner('AI is analyzing the image...'):
            # Perform prediction using the YOLO model
            results = model(image)

            # The results[0].plot() method returns an image with bounding boxes drawn on it
            # The image is a NumPy array in BGR format.
            result_plot = results[0].plot()

            # Convert the color format from BGR (used by OpenCV) to RGB (used by PIL/Streamlit)
            result_image = Image.fromarray(result_plot[..., ::-1])

        with col2:
            st.image(result_image, caption="AI Analysis Result", use_container_width=True)

        # Display the details of the detections
        st.subheader("Detection Details:")
        detections = results[0].boxes.data
        if len(detections) == 0:
            st.success("No abnormalities were detected in this image.")
        else:
            for i, det in enumerate(detections):
                # det is a tensor with format [x1, y1, x2, y2, confidence, class_id]
                label = model.names[int(det[5])]
                confidence = float(det[4])
                st.write(f"- Detection {i + 1}: **{label}** (Confidence: {confidence:.2%})")