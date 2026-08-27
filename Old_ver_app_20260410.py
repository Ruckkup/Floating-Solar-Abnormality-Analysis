# --- IMPORTS ---
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import pandas as pd
from collections import Counter
import exiftool
import tempfile
import cv2
import numpy as np
import io
import simplekml
import zipfile
import re
import torch

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Solar Panel Abnormality Analysis",
    layout="wide"
)

# --- HELPER FUNCTIONS ---
def get_gps_data(image_path, et=None):
    """Extract GPS coordinates from image metadata. If 'et' is provided, it's used for efficiency."""

    def _get_metadata_internal(et_instance):
        # The exiftool library returns a list of dictionaries. We want the first one.
        results = et_instance.get_metadata(image_path)
        if results:
            return results[0]
        return None

    metadata = None
    if et:
        try:
            # Use the provided, persistent ExifToolHelper instance
            metadata = _get_metadata_internal(et)
        except Exception:
            # In batch mode, prevent one bad file from stopping the whole process
            return None, None, {}
    else:
        # Standalone mode for single file analysis, creating a new instance
        try:
            with exiftool.ExifToolHelper() as et_instance:
                metadata = _get_metadata_internal(et_instance)
        except (RuntimeError, exiftool.exceptions.ExifToolExecuteError):
            try:
                # Fallback to the local executable if not found in PATH
                local_executable = os.path.join(os.path.dirname(__file__), "exiftool.exe")
                if os.path.exists(local_executable):
                    with exiftool.ExifToolHelper(executable=local_executable) as et_instance:
                        metadata = _get_metadata_internal(et_instance)
                else:
                    return None, None, {}
            except Exception:
                return None, None, {}
        except Exception:
            return None, None, {}

    if not metadata:
        return None, None, {}

    try:
        lat, lon = None, None

        # Priority order of known GPS tag pairs (DJI thermal, XMP, EXIF, Composite)
        gps_tag_pairs = [
            ('XMP:GPSLatitude',      'XMP:GPSLongitude'),
            ('EXIF:GPSLatitude',     'EXIF:GPSLongitude'),
            ('GPS:GPSLatitude',      'GPS:GPSLongitude'),
            ('Composite:GPSLatitude','Composite:GPSLongitude'),
        ]

        for lat_key, lon_key in gps_tag_pairs:
            if lat_key in metadata and lon_key in metadata:
                raw_lat = metadata[lat_key]
                raw_lon = metadata[lon_key]
                # Values may already be signed floats, or strings like "13.123 N"
                lat = _parse_coord(raw_lat, metadata.get('EXIF:GPSLatitudeRef', ''))
                lon = _parse_coord(raw_lon, metadata.get('EXIF:GPSLongitudeRef', ''))
                if lat is not None and lon is not None:
                    break

        # Fallback: Composite:GPSPosition "lat, lon" string
        if lat is None and 'Composite:GPSPosition' in metadata:
            pos_str = metadata['Composite:GPSPosition']
            parts = pos_str.split(',')
            if len(parts) == 2:
                lat_str, lon_str = parts
                lat = float(lat_str.split()[0])
                lon = float(lon_str.strip().split()[0])
                if 'S' in lat_str: lat = -lat
                if 'W' in lon_str: lon = -lon

        return lat, lon, metadata

    except (ValueError, IndexError, TypeError):
        return None, None, metadata


def _parse_coord(value, ref=''):
    """Parse a coordinate value that may be a float or a DMS string."""
    try:
        result = float(value)
        # If already negative, ref doesn't matter
        if result < 0:
            return result
        if ref in ('S', 'W'):
            return -result
        return result
    except (ValueError, TypeError):
        return None

def make_clickable_link(lat, lon):
    if lat is not None and lon is not None:
        url = f"https://www.google.com/maps?q={lat},{lon}"
        return f'<a href="{url}" target="_blank">Open Link</a>'
    return "N/A"

def summarize_detections(results, model):
    detections = results[0].boxes.data
    if len(detections) == 0:
        return "✅ No abnormalities detected", []
    labels = [model.names[int(det[5])] for det in detections]
    summary = Counter(labels)
    summary_text = "⚠️ " + ", ".join([f"{count} {label}" for label, count in summary.items()])
    return summary_text, labels

def safe_filename(name):
    """Convert a filename to a safe string for use inside ZIP/KMZ."""
    return re.sub(r'[^\w.\-]', '_', name)

# --- MODEL LOADING ---
MODEL_PATH = 'best.pt'

@st.cache_resource
def load_yolo_model(path):
    if not os.path.exists(path):
        return None
    try:
        model = YOLO(path)
        return model
    except Exception:
        return None

model = load_yolo_model(MODEL_PATH)
if not model:
    st.error("Failed to load model. Please ensure 'best.pt' is in the project directory.")
    st.stop()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

# --- UI & LAYOUT ---
st.title("☀️ Floating Solar Abnormality Analysis")

with st.sidebar:
    st.header("⚙️ Analysis Settings")
    analysis_mode = st.radio(
        "Select Analysis Mode",
        ('Single File Analysis', 'Multiple Files Analysis'),
        help="Choose 'Single File' for detailed view, or 'Multiple Files' to process many images for a summary report."
    )

    if analysis_mode == 'Single File Analysis':
        uploaded_media = st.file_uploader(
            "Upload a single thermal image", type=["jpg", "jpeg", "png"], accept_multiple_files=False
        )
    else:
        uploaded_media = st.file_uploader(
            "Upload thermal images", type=["jpg", "jpeg", "png"], accept_multiple_files=True
        )

    confidence_threshold = st.slider(
        "Confidence Threshold", 0.0, 1.0, 0.40, 0.05
    )
    st.info("The AI will only show results with confidence higher than this value.")

# -----------------------------------------------------
# --- MODE 1: SINGLE FILE ANALYSIS ---
# -----------------------------------------------------
if analysis_mode == 'Single File Analysis':
    if uploaded_media is not None:
        st.subheader("Single Image Analysis")
        col1, col2 = st.columns(2)

        original_image = Image.open(uploaded_media)
        with col1:
            st.image(original_image, caption=f"Original Image: {uploaded_media.name}", use_container_width=True)

        with col2:
            with st.spinner("Analyzing..."):
                ai_results = model(original_image, conf=confidence_threshold, verbose=False, device=device)
                analyzed_image_bgr = ai_results[0].plot()
                analyzed_image_rgb = cv2.cvtColor(analyzed_image_bgr, cv2.COLOR_BGR2RGB)
                st.image(analyzed_image_rgb, caption="Analyzed Image", use_container_width=True)

        st.markdown("---")
        summary_text, _ = summarize_detections(ai_results, model)
        st.header(f"Analysis Result: {summary_text}")

        st.markdown("#### Geolocation Data")
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_media.name)[1]) as tmp:
            tmp.write(uploaded_media.getbuffer())
            temp_path = tmp.name

        latitude, longitude, raw_meta = get_gps_data(temp_path)
        if latitude is not None and longitude is not None:
            map_link_url = make_clickable_link(latitude, longitude).split('href="')[1].split('"')[0]
            st.success(f"📍 GPS Found: [Lat: {latitude:.6f}, Lon: {longitude:.6f}]({map_link_url})")
            map_df = pd.DataFrame([{"latitude": latitude, "longitude": longitude}])
            st.map(map_df, zoom=15)
        else:
            st.warning("⚠️ Could not extract GPS data from this image.")
            if raw_meta:
                with st.expander("🔍 Debug: All metadata tags found in image"):
                    gps_keys = {k: v for k, v in raw_meta.items() if 'gps' in k.lower() or 'geo' in k.lower()}
                    if gps_keys:
                        st.write("**GPS-related tags:**", gps_keys)
                    else:
                        st.write("No GPS-related tags found at all.")
                    st.write("**All tags:**", raw_meta)
            else:
                st.error("ExifTool could not read the file. Check that exiftool.exe is present.")

        os.remove(temp_path)
    else:
        st.info("Please upload a single image in the sidebar to begin.")

# -----------------------------------------------------
# --- MODE 2: BATCH ANALYSIS ---
# -----------------------------------------------------
else:
    if uploaded_media:
        all_results_data = []
        abnormality_locations = []
        total_detections_counter = Counter()
        files_with_abnormalities = 0

        progress_bar = st.progress(0, text="Starting analysis...")
        
        # OPTIMIZATION: Use a single ExifTool process for all files to prevent slowdown.
        executable = os.path.join(os.path.dirname(__file__), "exiftool.exe")
        exiftool_executable = executable if os.path.exists(executable) else None

        try:
            with exiftool.ExifToolHelper(executable=exiftool_executable) as et:
                for i, uploaded_file in enumerate(uploaded_media):
                    progress_text = f"Processing: {uploaded_file.name} ({i + 1}/{len(uploaded_media)})"
                    progress_bar.progress((i + 1) / len(uploaded_media), text=progress_text)

                    image = Image.open(uploaded_file)
                    temp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            temp_path = tmp.name

                        # Pass the running exiftool helper 'et' to the function for efficiency
                        latitude, longitude, _ = get_gps_data(temp_path, et=et)
                        ai_results = model(image, conf=confidence_threshold, verbose=False, device=device)
                        summary_text, detected_labels = summarize_detections(ai_results, model)

                        # --- Render analyzed image to bytes for KMZ embedding ---
                        analyzed_image_bgr = ai_results[0].plot()
                        analyzed_image_rgb = cv2.cvtColor(analyzed_image_bgr, cv2.COLOR_BGR2RGB)
                        pil_analyzed = Image.fromarray(analyzed_image_rgb)
                        img_buffer = io.BytesIO()
                        pil_analyzed.save(img_buffer, format="JPEG")
                        image_bytes = img_buffer.getvalue()

                        if detected_labels:
                            files_with_abnormalities += 1
                            total_detections_counter.update(detected_labels)
                            if latitude is not None and longitude is not None:
                                for label in detected_labels:
                                    abnormality_locations.append({
                                        "latitude": latitude,
                                        "longitude": longitude,
                                        "type": label,
                                        "filename": uploaded_file.name,
                                        "safe_image_name": safe_filename(os.path.splitext(uploaded_file.name)[0]) + ".jpg",
                                        "image_bytes": image_bytes,
                                    })

                        all_results_data.append({
                            "File Name": uploaded_file.name,
                            "Result": summary_text,
                            "Latitude": f"{latitude:.6f}" if latitude is not None else "N/A",
                            "Longitude": f"{longitude:.6f}" if longitude is not None else "N/A",
                            "Google Maps": make_clickable_link(latitude, longitude)
                        })
                    finally:
                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)
        except (RuntimeError, exiftool.exceptions.ExifToolExecuteError) as e:
            st.error(f"Could not start ExifTool. Please ensure exiftool.exe is in the project root. Details: {e}")
            st.stop()

        progress_bar.empty()

        # --- Display Results ---
        st.header("📊 Analysis Report")
        col1, col2 = st.columns(2)
        col1.metric("Total Files Analyzed", f"{len(uploaded_media)}")
        col2.metric("Files with Abnormalities", f"{files_with_abnormalities}")

        if total_detections_counter:
            st.markdown("#### Total Abnormalities by Type")
            metric_cols = st.columns(len(total_detections_counter))
            for i, (name, count) in enumerate(total_detections_counter.items()):
                with metric_cols[i]:
                    st.metric(label=name, value=f"{count} points")

        if abnormality_locations:
            st.markdown("---")
            st.subheader("📍 Abnormality Location Map")
            map_df = pd.DataFrame(abnormality_locations)
            st.map(map_df, latitude='latitude', longitude='longitude', size=20)

        st.markdown("---")
        st.subheader("📄 Detailed Results per File")
        df_results = pd.DataFrame(all_results_data)
        st.markdown(df_results.to_html(escape=False, index=False), unsafe_allow_html=True)

        # --- EXPORT SECTION ---
        st.markdown("---")
        st.subheader("⬇️ Export Results")

        # Prepare Excel
        df_export = df_results.copy()
        if "Google Maps" in df_export.columns:
            df_export = df_export.drop(columns=["Google Maps"])

        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df_export.to_excel(writer, index=False, sheet_name='AnalysisReport')
        excel_data = output.getvalue()

        # Prepare KMZ
        kmz_data = None
        if abnormality_locations:
            kml = simplekml.Kml(name="Floating Solar Abnormalities Report")

            # styles are still defined per‑type
            styles = {
                "Hot spot": simplekml.Style(
                    iconstyle=simplekml.IconStyle(color='ffa500ff', scale=1.2)
                ),
                "Bypass diode": simplekml.Style(
                    iconstyle=simplekml.IconStyle(color='ff00ffff', scale=1.2)
                ),
            }
            default_style = simplekml.Style(
                iconstyle=simplekml.IconStyle(color='ffffffff', scale=1.0)
            )

            # create a folder for each anomaly type so the layers can be toggled
            folders = {}
            for loc in abnormality_locations:
                folder = folders.get(loc['type'])
                if folder is None:
                    folder = kml.newfolder(name=loc['type'])
                    folders[loc['type']] = folder

                pnt = folder.newpoint(name=loc['type'])
                pnt.coords = [(loc['longitude'], loc['latitude'])]
                img_path = f"images/{loc['safe_image_name']}"
                desc_html = (
                    f"<![CDATA[<p>File: {loc['filename']}<br>Type: {loc['type']}<br>"
                    f"Lat: {loc['latitude']:.6f}, Lon: {loc['longitude']:.6f}</p>"
                    f"<img src=\"{img_path}\" width=\"600\"/>]]>"
                )
                pnt.description = desc_html
                pnt.style = styles.get(loc['type'], default_style)

            kml_str = kml.kml()
            kmz_io = io.BytesIO()
            with zipfile.ZipFile(kmz_io, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("doc.kml", kml_str)
                # avoid duplicate images
                written_images = set()
                for loc in abnormality_locations:
                    img_name = loc['safe_image_name']
                    if img_name not in written_images and loc.get('image_bytes'):
                        zf.writestr(f"images/{img_name}", loc['image_bytes'])
                        written_images.add(img_name)
            kmz_data = kmz_io.getvalue()

        # FIX: Define dl_col1, dl_col2 before using them
        dl_col1, dl_col2 = st.columns(2)

        with dl_col1:
            st.download_button(
                label="📥 Download Report (.xlsx)",
                data=excel_data,
                file_name="solar_analysis_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

        with dl_col2:
            if kmz_data:
                st.download_button(
                    label="🌍 Download for Google Earth (.kmz)",
                    data=kmz_data,
                    file_name="abnormality_locations.kmz",
                    mime="application/vnd.google-earth.kmz",
                    use_container_width=True
                )
            else:
                st.button(
                    "🌍 Download for Google Earth (.kmz)",
                    disabled=True,
                    use_container_width=True,
                    help="No abnormality locations found to export."
                )

    else:
        st.info("Please upload images in the sidebar to begin batch analysis.")