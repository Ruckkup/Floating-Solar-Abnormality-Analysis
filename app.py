# --- IMPORTS ---
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import pandas as pd
from collections import Counter
import exiftool
import tempfile

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Solar Panel Abnormality Analysis",
    layout="wide"
)


# --- HELPER FUNCTIONS ---

def get_gps_data(image_path):
    """
    Intelligently extracts GPS data by adapting to the execution environment.
    Tries the system-wide ExifTool first (for Hugging Face), then falls back
    to a local executable (for local Windows development).

    Args:
        image_path (str): The file path of the image.

    Returns:
        tuple: (latitude, longitude) or (None, None).
    """
    metadata = None

    # --- Attempt 1: System-wide ExifTool (for Hugging Face / Linux) ---
    try:
        with exiftool.ExifToolHelper() as et:
            metadata = et.get_metadata(image_path)[0]
    except exiftool.exceptions.ExifToolNotFoundError:
        # This error means the system-wide command was not found.
        # Now, try the local fallback method.

        # --- Attempt 2: Local exiftool.exe (for Windows) ---
        try:
            local_executable = os.path.join(os.path.dirname(__file__), "exiftool.exe")
            if os.path.exists(local_executable):
                with exiftool.ExifToolHelper(executable=local_executable) as et:
                    metadata = et.get_metadata(image_path)[0]
            else:
                # This helps in debugging if the local .exe is missing
                st.warning("System-wide ExifTool not found. Could not find local 'exiftool.exe' either.")
                return None, None
        except Exception as e:
            # If the local version also fails, log it for debugging
            st.warning(f"Local exiftool.exe failed to run: {e}")
            return None, None

    except Exception as e:
        # Catch any other unexpected errors during metadata extraction
        st.warning(f"An unexpected error occurred while reading metadata: {e}")
        return None, None

    # If we failed to get metadata by any method, return None
    if not metadata:
        return None, None

    # --- Parse the extracted metadata ---
    # This part of the code is now the same for both environments
    try:
        lat, lon = None, None
        # Prioritize XMP tags which are common for DJI drones
        if 'XMP:GPSLatitude' in metadata and 'XMP:GPSLongitude' in metadata:
            lat, lon = float(metadata['XMP:GPSLatitude']), float(metadata['XMP:GPSLongitude'])
        # Fallback to the composite tag which combines lat/lon into a string
        elif 'Composite:GPSPosition' in metadata:
            pos_str = metadata['Composite:GPSPosition']
            lat_str, lon_str = pos_str.split(',')
            lat = float(lat_str.split()[0])
            lon = float(lon_str.strip().split()[0])
            if 'S' in lat_str: lat = -lat
            if 'W' in lon_str: lon = -lon

        return lat, lon

    except (ValueError, IndexError, TypeError):
        # This handles cases where GPS tags exist but are corrupted or in an unexpected format
        return None, None


def make_clickable_link(lat, lon):
    """Creates a clickable Google Maps link for the DataFrame."""
    if lat is not None and lon is not None:
        url = f"https://www.google.com/maps?q={lat},{lon}"
        return f'<a href="{url}" target="_blank">Open Link</a>'
    return "N/A"


def summarize_detections(results, model):
    """Summarizes detections into a text string and a list of labels."""
    detections = results[0].boxes.data
    if len(detections) == 0:
        return "✅ No abnormalities detected", []

    labels = [model.names[int(det[5])] for det in detections]
    summary = Counter(labels)
    summary_text = "⚠️ " + ", ".join([f"{count} {label}" for label, count in summary.items()])
    return summary_text, labels


# --- MODEL LOADING ---
MODEL_PATH = 'best.pt'


@st.cache_resource
def load_yolo_model(path):
    """Loads and caches the YOLO model."""
    if not os.path.exists(path):
        return None
    try:
        model = YOLO(path)
        return model
    except Exception:
        return None


model = load_yolo_model(MODEL_PATH)
if not model:
    st.error(f"Failed to load model. Please ensure 'best.pt' is in the project directory.")
    st.stop()

# --- UI & LAYOUT ---
st.title("☀️ Floating Solar Abnormality Analysis")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("⚙️ Analysis Settings")

    uploaded_files = st.file_uploader(
        "Upload thermal images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0, max_value=1.0, value=0.40, step=0.05
    )
    st.info("The AI will only show results with confidence higher than the selected value.")

# --- MAIN LOGIC ---
if uploaded_files:
    if st.button(f"🚀 Analyze {len(uploaded_files)} Image(s)"):

        # --- Initialization ---
        all_results_data = []
        abnormality_locations = []
        total_detections_counter = Counter()
        files_with_abnormalities = 0

        progress_bar = st.progress(0, text="Starting analysis...")

        for i, uploaded_file in enumerate(uploaded_files):
            progress_text = f"Processing: {uploaded_file.name} ({i + 1}/{len(uploaded_files)})"
            progress_bar.progress((i + 1) / len(uploaded_files), text=progress_text)

            image = Image.open(uploaded_file)
            temp_path = None

            try:
                # Save to a temporary file for ExifTool to read the path
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    temp_path = tmp.name

                # --- Run Analysis using our robust functions ---
                latitude, longitude = get_gps_data(temp_path)
                ai_results = model(image, conf=confidence_threshold, verbose=False)
                summary_text, detected_labels = summarize_detections(ai_results, model)

                # --- Process Results & Collect Data for the Map ---
                if detected_labels:
                    files_with_abnormalities += 1
                    total_detections_counter.update(detected_labels)
                    if latitude is not None and longitude is not None:
                        # Add a pin for each abnormality found in this image
                        for label in detected_labels:
                            abnormality_locations.append({
                                "latitude": latitude,
                                "longitude": longitude,
                                "type": label  # This can be used later to color pins
                            })

                # --- Prepare data for the summary table ---
                all_results_data.append({
                    "File Name": uploaded_file.name,
                    "Result": summary_text,
                    "Latitude": f"{latitude:.6f}" if latitude is not None else "N/A",
                    "Longitude": f"{longitude:.6f}" if longitude is not None else "N/A",
                    "Google Maps": make_clickable_link(latitude, longitude)
                })

            finally:
                # Clean up the temporary file
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        progress_bar.empty()

        # --- Display Results Section ---
        st.header("📊 Analysis Report")

        # --- Overall Summary Metrics ---
        col1, col2 = st.columns(2)
        col1.metric("Total Files Analyzed", f"{len(uploaded_files)}")
        col2.metric("Files with Abnormalities", f"{files_with_abnormalities}")

        if total_detections_counter:
            st.markdown("#### Total Abnormalities by Type")
            # Create columns for each metric to align them nicely
            metric_cols = st.columns(len(total_detections_counter))
            for i, (name, count) in enumerate(total_detections_counter.items()):
                with metric_cols[i]:
                    st.metric(label=name, value=f"{count} points")

        # --- Abnormality Map ---
        if abnormality_locations:
            st.markdown("---")
            st.subheader("📍 Abnormality Location Map")
            map_df = pd.DataFrame(abnormality_locations)
            # Use specific columns for lat/lon and increase pin size for visibility
            st.map(map_df, latitude='latitude', longitude='longitude', size=20)
            st.info(
                "Each pin represents an abnormality found. The pin is placed at the GPS location of the image file.")

        # --- Detailed Results Table ---
        st.markdown("---")
        st.subheader("📄 Detailed Results per File")
        df_results = pd.DataFrame(all_results_data)
        # Render the DataFrame as HTML to make the links clickable
        st.markdown(df_results.to_html(escape=False, index=False), unsafe_allow_html=True)

else:
    # Initial instruction message when no files are uploaded
    st.info("Please upload images and set your desired confidence level in the sidebar to begin.")