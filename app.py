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

# --- HELPER FUNCTIONS (No changes needed here) ---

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
                st.warning(f"ExifTool not found. Ensure 'exiftool' is installed or 'exiftool.exe' is in the root directory.")
                return None, None
        except Exception as e:
            st.warning(f"Local exiftool.exe failed: {e}")
            return None, None
    except Exception as e:
        st.warning(f"Metadata read error for {os.path.basename(image_path)}: {e}")
        return None, None

    if not metadata:
        return None, None

    try:
        if 'XMP:GPSLatitude' in metadata and 'XMP:GPSLongitude' in metadata:
            return float(metadata['XMP:GPSLatitude']), float(metadata['XMP:GPSLongitude'])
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
        "Confidence Threshold", 0.0, 1.0, 0.40, 0.05
    )
    st.info("The AI will only show results with confidence higher than the selected value.")
    
    # <<< CHANGE: Add a button to clear results and start over
    if 'analysis_done' in st.session_state and st.session_state.analysis_done:
        if st.button("Clear Results & Start Over"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


# --- INITIALIZE SESSION STATE ---
# <<< CHANGE: Initialize state to hold results
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
    st.session_state.results_data = []
    st.session_state.summary_metrics = {}

# --- MAIN LOGIC ---

# Part 1: Calculation (only runs when button is clicked)
if uploaded_files:
    if st.button(f"🚀 Analyze {len(uploaded_files)} Image(s)"):
        with st.spinner('Analyzing images... Please wait.'):
            # Reset state for new analysis
            st.session_state.results_data = []
            st.session_state.summary_metrics = {}
            
            all_results_data_temp = []
            abnormality_locations_temp = []
            total_detections_counter = Counter()
            files_with_abnormalities = 0
            
            for uploaded_file in uploaded_files:
                image = Image.open(uploaded_file).convert("RGB")
                result_image = None
                temp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        temp_path = tmp.name

                    latitude, longitude = get_gps_data(temp_path)
                    ai_results = model(image, conf=confidence_threshold, verbose=False)
                    summary_text, detected_labels = summarize_detections(ai_results, model)

                    if detected_labels:
                        files_with_abnormalities += 1
                        total_detections_counter.update(detected_labels)
                        if latitude is not None and longitude is not None:
                            abnormality_locations_temp.append({
                                "latitude": latitude, "longitude": longitude,
                                "popup": f"{uploaded_file.name}<br><b>{summary_text.replace('⚠️ ', '')}</b>",
                                "type": detected_labels[0]
                            })
                        result_plot = ai_results[0].plot()
                        result_image = Image.fromarray(result_plot[..., ::-1])

                    all_results_data_temp.append({
                        "file": uploaded_file.name, "original_image": image, "result_image": result_image,
                        "summary": summary_text, "lat": latitude, "lon": longitude,
                    })
                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)
            
            # <<< CHANGE: Save all results into session state
            st.session_state.results_data = all_results_data_temp
            st.session_state.summary_metrics = {
                "total_files": len(uploaded_files),
                "files_with_abnormalities": files_with_abnormalities,
                "detections_counter": total_detections_counter,
                "locations": abnormality_locations_temp
            }
            st.session_state.analysis_done = True
            st.rerun() # <<< CHANGE: Rerun immediately to exit the button's "True" state and move to display logic

# Part 2: Display (runs whenever analysis_done is True)
if st.session_state.analysis_done:
    tab1, tab2 = st.tabs(["📊 Analysis Report", "📄 Detailed Results"])

    with tab1:
        st.header("📈 Overall Summary")
        summary = st.session_state.summary_metrics
        col1, col2 = st.columns(2)
        col1.metric("Total Files Analyzed", summary.get("total_files", 0))
        col2.metric("Files with Abnormalities", summary.get("files_with_abnormalities", 0))

        if summary.get("detections_counter"):
            st.markdown("#### Total Abnormalities by Type")
            counter = summary["detections_counter"]
            metric_cols = st.columns(len(counter))
            for i, (name, count) in enumerate(counter.items()):
                with metric_cols[i]:
                    st.metric(label=name, value=f"{count} points")

        if summary.get("locations"):
            st.markdown("---")
            st.subheader("📍 Abnormality Location Map")
            map_df = pd.DataFrame(summary["locations"])
            if not map_df.empty:
                map_center = [map_df['latitude'].mean(), map_df['longitude'].mean()]
                m = folium.Map(location=map_center, zoom_start=12)
                color_map = {'Hotspot': 'red', 'String Hot': 'orange', 'Bypass Diode Active': 'blue', 'Dirt': 'brown'}
                for _, loc in map_df.iterrows():
                    folium.Marker(
                        [loc['latitude'], loc['longitude']],
                        popup=folium.Popup(loc['popup'], max_width=300),
                        icon=folium.Icon(color=color_map.get(loc['type'], 'gray'))
                    ).add_to(m)
                st_folium(m, width=None, height=500, returned_objects=[])
                st.info("Click on a pin to see details. Pin colors represent the type of abnormality found.")

    with tab2:
        st.header("📂 Results per File")
        for result in st.session_state.results_data:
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
    if not uploaded_files:
        st.info("Please upload images and set your desired confidence level in the sidebar to begin.")