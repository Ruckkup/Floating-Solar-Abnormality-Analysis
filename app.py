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

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Solar Panel Abnormality Analysis",
    layout="wide"
)

# --- HELPER FUNCTIONS (No changes needed here) ---
def get_gps_data(image_path):
    metadata = None
    try:
        with exiftool.ExifToolHelper() as et:
            metadata = et.get_metadata(image_path)[0]
    except exiftool.exceptions.ExifToolNotFoundError:
        try:
            local_executable = os.path.join(os.path.dirname(__file__), "exiftool.exe")
            if os.path.exists(local_executable):
                with exiftool.ExifToolHelper(executable=local_executable) as et:
                    metadata = et.get_metadata(image_path)[0]
            else:
                return None, None
        except Exception:
            return None, None
    except Exception:
        return None, None

    if not metadata:
        return None, None

    try:
        lat, lon = None, None
        if 'XMP:GPSLatitude' in metadata and 'XMP:GPSLongitude' in metadata:
            lat, lon = float(metadata['XMP:GPSLatitude']), float(metadata['XMP:GPSLongitude'])
        elif 'Composite:GPSPosition' in metadata:
            pos_str = metadata['Composite:GPSPosition']
            lat_str, lon_str = pos_str.split(',')
            lat = float(lat_str.split()[0])
            lon = float(lon_str.strip().split()[0])
            if 'S' in lat_str: lat = -lat
            if 'W' in lon_str: lon = -lon
        return lat, lon
    except (ValueError, IndexError, TypeError):
        return None, None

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
    st.error(f"Failed to load model. Please ensure 'best.pt' is in the project directory.")
    st.stop()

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

# --- MAIN LOGIC (REVISED FOR AUTO-ANALYSIS) ---

# -----------------------------------------------------
# --- MODE 1: SINGLE FILE ANALYSIS (AUTO-RUN) ---
# -----------------------------------------------------
if analysis_mode == 'Single File Analysis':
    if uploaded_media is not None:
        st.subheader("Single Image Analysis")
        col1, col2 = st.columns(2)
        
        original_image = Image.open(uploaded_media)
        with col1:
            st.image(original_image, caption=f"Original Image: {uploaded_media.name}", use_container_width=True)
        
        # --- AUTO-ANALYSIS STARTS HERE (NO BUTTON) ---
        with col2:
            with st.spinner("Analyzing..."):
                ai_results = model(original_image, conf=confidence_threshold, verbose=False)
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
        
        latitude, longitude = get_gps_data(temp_path)
        if latitude is not None and longitude is not None:
            map_link_url = make_clickable_link(latitude, longitude).split('href="')[1].split('"')[0]
            st.success(f"📍 GPS Found: [Lat: {latitude:.6f}, Lon: {longitude:.6f}]({map_link_url})")
            map_df = pd.DataFrame([{"latitude": latitude, "longitude": longitude}])
            st.map(map_df, zoom=15)
        else:
            st.warning("Could not extract GPS data from this image.")
        
        os.remove(temp_path)
    else:
        st.info("Please upload a single image in the sidebar to begin.")

# -----------------------------------------------------
# --- MODE 2: BATCH ANALYSIS (REVISED WITH EXPORTS) ---
# -----------------------------------------------------
else: # Batch Analysis
    if uploaded_media:
        # --- AUTO-ANALYSIS STARTS HERE (NO BUTTON) ---
        all_results_data = []
        abnormality_locations = []
        total_detections_counter = Counter()
        files_with_abnormalities = 0

        progress_bar = st.progress(0, text="Starting analysis...")
        
        uploaded_files = uploaded_media

        for i, uploaded_file in enumerate(uploaded_files):
            progress_text = f"Processing: {uploaded_file.name} ({i + 1}/{len(uploaded_files)})"
            progress_bar.progress((i + 1) / len(uploaded_files), text=progress_text)

            image = Image.open(uploaded_file)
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
                        # เก็บข้อมูลชื่อไฟล์ไปด้วยเพื่อใช้ใน KML description
                        for label in detected_labels:
                            abnormality_locations.append({
                                "latitude": latitude, 
                                "longitude": longitude, 
                                "type": label,
                                "filename": uploaded_file.name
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

        progress_bar.empty()

        # --- Display Results Section (เหมือนเดิม) ---
        st.header("📊 Analysis Report")
        col1, col2 = st.columns(2)
        col1.metric("Total Files Analyzed", f"{len(uploaded_files)}")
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
        
        # --- *** NEW: EXPORT SECTION *** ---
        st.markdown("---")
        st.subheader("⬇️ Export Results")
        
        # เตรียมข้อมูลสำหรับปุ่มดาวน์โหลด
        df_export = df_results.copy()
        # ลบคอลัมน์ HTML ที่ไม่จำเป็นสำหรับ Excel
        if "Google Maps" in df_export.columns:
            df_export = df_export.drop(columns=["Google Maps"])

        # ใช้ Buffer ใน memory แทนการสร้างไฟล์จริง
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df_export.to_excel(writer, index=False, sheet_name='AnalysisReport')
        
        excel_data = output.getvalue()

        # สร้าง KML file ใน memory
        kml_data = None
        if abnormality_locations:
            kml = simplekml.Kml(name="Floating Solar Abnormalities Report")
            
            # สร้าง Style สำหรับแต่ละประเภทของความผิดปกติ เพื่อให้หมุดใน Google Earth มีสีต่างกัน
            # KML Color format is AABBGGRR (Alpha, Blue, Green, Red) in Hex
            styles = {
                "Hot spot": simplekml.Style(iconstyle=simplekml.IconStyle(color='ffa500ff', scale=1.2)), # สีแดง (ff Red, 00 Green, 00 Blue)
                "Bypass diode": simplekml.Style(iconstyle=simplekml.IconStyle(color='ff00ffff', scale=1.2)), # สีเหลือง (ff Red, ff Green, 00 Blue)
                # --- คุณสามารถเพิ่ม Style สำหรับ Class อื่นๆ ของคุณได้ที่นี่ ---
                # "ClassNameFromModel": simplekml.Style(iconstyle=simplekml.IconStyle(color='AABBGGRR', scale=1.2)),
            }
            # Style สำหรับหมุดที่ไม่ตรงกับเงื่อนไขข้างบน
            default_style = simplekml.Style(iconstyle=simplekml.IconStyle(color='ffffffff', scale=1.0)) # สีขาว

            for loc in abnormality_locations:
                pnt = kml.newpoint(name=loc['type'])
                pnt.coords = [(loc['longitude'], loc['latitude'])]
                pnt.description = f"File: {loc['filename']}\nType: {loc['type']}\nLat: {loc['latitude']:.6f}, Lon: {loc['longitude']:.6f}"
                
                # กำหนด Style ให้กับหมุด โดยใช้ default ถ้าไม่พบใน styles dictionary
                pnt.style = styles.get(loc['type'], default_style)
                    
            kml_data = kml.kml()

        # สร้างคอลัมน์สำหรับวางปุ่ม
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
            if kml_data: # แสดงปุ่มก็ต่อเมื่อมีข้อมูลตำแหน่งผิดปกติเท่านั้น
                st.download_button(
                    label="🌍 Download for Google Earth (.kml)",
                    data=kml_data,
                    file_name="abnormality_locations.kml",
                    mime="application/vnd.google-earth.kml+xml",
                    use_container_width=True
                )
            else:
                st.button("🌍 Download for Google Earth (.kml)", disabled=True, use_container_width=True, help="No abnormality locations found to export.")

    else:
        st.info("Please upload images in the sidebar to begin batch analysis.")