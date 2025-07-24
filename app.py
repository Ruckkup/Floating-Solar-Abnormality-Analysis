# --- IMPORTS ---
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import pandas as pd
from collections import Counter
import exiftool
import tempfile
import folium
from streamlit_folium import st_folium

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Solar Panel Abnormality Analysis",
    layout="wide"
)

# --- HELPER FUNCTIONS (Your functions are great, no major changes needed) ---

def get_gps_data(image_path):
    """Extracts GPS data using exiftool, with fallbacks for different environments."""
    metadata = None
    try:
        with exiftool.ExifToolHelper() as et:
            metadata = et.get_metadata(image_path)[0]
    except exiftool.exceptions.ExifToolNotFoundError:
        try:
            local_executable = "exiftool.exe" # Simple path for local dev
            if os.path.exists(local_executable):
                with exiftool.ExifToolHelper(executable=local_executable) as et:
                    metadata = et.get_metadata(image_path)[0]
            else:
                st.warning(f"ExifTool not found. Please ensure 'exiftool' is installed (for Linux/Mac) or 'exiftool.exe' is in the root directory (for Windows).")
                return None, None
        except Exception as e:
            st.warning(f"Local exiftool.exe failed to run: {e}")
            return None, None
    except Exception as e:
        st.warning(f"An unexpected error occurred while reading metadata from {os.path.basename(image_path)}: {e}")
        return None, None

    if not metadata:
        return None, None

    try:
        if 'XMP:GPSLatitude' in metadata and 'XMP:GPSLongitude' in metadata:
            lat, lon = float(metadata['XMP:GPSLatitude']), float(metadata['XMP:GPSLongitude'])
            return lat, lon
        elif 'Composite:GPSPosition' in metadata:
            pos_str = metadata['Composite:GPSPosition']
            lat_str, lon_str = pos_str.split(',')
            lat = float(lat_str.split()[0])
            lon = float(lon_str.strip().split()[0])
            if 'S' in lat_str: lat = -lat
            if 'W' in lon_str: lon = -lon
            return lat, lon
    except (ValueError, KeyError, IndexError, TypeError):
        return None, None
    return None, None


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
        return YOLO(path)
    except Exception:
        return None

model = load_yolo_model(MODEL_PATH)
if not model:
    st.error("Failed to load model. Please ensure 'best.pt' is in the project directory.")
    st.stop()

# --- UI & LAYOUT ---
st.title("☀️ Floating Solar Abnormality Analysis")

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

        # --- Create tabs for a cleaner UI ---
        tab1, tab2 = st.tabs(["📊 Analysis Report", "📄 Detailed Results"])

        # Process each file and store results temporarily
        for i, uploaded_file in enumerate(uploaded_files):
            progress_text = f"Processing: {uploaded_file.name} ({i + 1}/{len(uploaded_files)})"
            progress_bar.progress((i + 1) / len(uploaded_files), text=progress_text)
            
            image = Image.open(uploaded_file).convert("RGB") # Ensure image is RGB
            result_image = None
            
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                    # PIL's save can sometimes strip EXIF, so we write the raw buffer
                    tmp.write(uploaded_file.getbuffer())
                    temp_path = tmp.name

                latitude, longitude = get_gps_data(temp_path)
                ai_results = model(image, conf=confidence_threshold, verbose=False)
                summary_text, detected_labels = summarize_detections(ai_results, model)

                if detected_labels:
                    files_with_abnormalities += 1
                    total_detections_counter.update(detected_labels)
                    if latitude is not None and longitude is not None:
                        abnormality_locations.append({
                            "latitude": latitude,
                            "longitude": longitude,
                            "popup": f"{uploaded_file.name}<br><b>{summary_text.replace('⚠️ ', '')}</b>",
                            "type": detected_labels[0] # Use first detection for pin color
                        })
                    
                    # Generate the result image with bounding boxes
                    result_plot = ai_results[0].plot() # BGR numpy array
                    result_image = Image.fromarray(result_plot[..., ::-1]) # Convert BGR to RGB

                all_results_data.append({
                    "file": uploaded_file.name,
                    "original_image": image,
                    "result_image": result_image,
                    "summary": summary_text,
                    "lat": latitude,
                    "lon": longitude,
                })

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
        
        progress_bar.empty()

        # --- Display Summary Report in Tab 1 ---
        with tab1:
            st.header("📈 Overall Summary")
            col1, col2 = st.columns(2)
            col1.metric("Total Files Analyzed", f"{len(uploaded_files)}")
            col2.metric("Files with Abnormalities", f"{files_with_abnormalities}")

            if total_detections_counter:
                st.markdown("#### Total Abnormalities by Type")
                metric_cols = st.columns(len(total_detections_counter))
                for i, (name, count) in enumerate(total_detections_counter.items()):
                    with metric_cols[i]:
                        st.metric(label=name, value=f"{count} points")

            # --- Interactive Map using Folium ---
            if abnormality_locations:
                st.markdown("---")
                st.subheader("📍 Abnormality Location Map")
                
                # Center the map on the average location
                map_df = pd.DataFrame(abnormality_locations)
                map_center = [map_df['latitude'].mean(), map_df['longitude'].mean()]
                m = folium.Map(location=map_center, zoom_start=12)

                # Color mapping for pins
                color_map = {'Hotspot': 'red', 'String Hot': 'orange', 'Bypass Diode Active': 'blue', 'Dirt': 'brown'}

                for loc in abnormality_locations:
                    folium.Marker(
                        [loc['latitude'], loc['longitude']],
                        popup=folium.Popup(loc['popup'], max_width=300),
                        icon=folium.Icon(color=color_map.get(loc['type'], 'gray')) # Default to gray
                    ).add_to(m)
                
                st_folium(m, width=None, height=500)
                st.info("Click on a pin to see details. Pin colors represent the type of abnormality found.")

        # --- Display Detailed Results in Tab 2 ---
        with tab2:
            st.header("📂 Results per File")
            for result in all_results_data:
                with st.expander(f"{result['file']} - {result['summary']}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.image(result['original_image'], caption="Original Image", use_container_width=True)
                    with col2:
                        if result['result_image']:
                            st.image(result['result_image'], caption="AI Analysis Result", use_container_width=True)
                        else:
                            st.info("No abnormalities were detected in this image.")
                    
                    if result['lat'] and result['lon']:
                        st.write(f"**GPS Location:** `{result['lat']:.6f}, {result['lon']:.6f}`")
                        st.link_button("Open in Google Maps", f"https://www.google.com/maps?q={result['lat']},{result['lon']}")

else:
    st.info("Please upload images and set your desired confidence level in the sidebar to begin.")