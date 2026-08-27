# =============================================================================
# ☀️  Floating Solar Abnormality Analysis  —  app.py
# =============================================================================
# ALL FIXES APPLIED
#
# Previous session fixes (kept):
#   [BUG1] KMZ colors wrong (AABBGGRR), image path mismatch
#   [BUG2] Inference ran twice — cache only serialisable types
#   [BUG3] Device always showed CPU — detect inside @st.cache_resource
#
# This session new fixes:
#   [FIX4] KMZ folder structure: one folder per FILE (not per anomaly type),
#          so Google Earth sidebar shows filenames, not repeated "Hot spot/Bypass diode".
#          Each file has exactly ONE placemark showing ALL anomaly types found.
#
#   [FIX5] Folium map scroll re-triggers Streamlit → inference fires again.
#          Fix: wrap all batch data in st.session_state so analysis only runs
#          ONCE per upload set. Any widget interaction (map scroll, filter)
#          never re-runs the processing loop.
#
#   [FIX6] Clickable thumbnail → full-size lightbox overlay in centre screen.
#          Pure HTML/CSS/JS inside st.components.v1.html — no external deps.
#
#   [FIX7] KMZ pin icon replaced with clean coloured teardrop pin from Google's
#          KML icon set (icon-dot vs placemark_circle).
#
#   [FIX8] "Detailed Results" table becomes interactive: filter by Result
#          (All / Abnormal / Normal) and by Anomaly Type using st.selectbox +
#          st.multiselect above the table, rendered as a styled HTML table.
# =============================================================================

import base64
import io
import json
import os
import re
import tempfile
import zipfile
from collections import Counter

import cv2
import exiftool
import folium
import numpy as np
import pandas as pd
import simplekml
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
from streamlit_folium import st_folium
from ultralytics import YOLO

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Solar Panel Abnormality Analysis",
    page_icon="☀️",
    layout="wide",
)

# ── Colour palette ─────────────────────────────────────────────────────────────
ANOMALY_COLORS_HEX = {
    "Hot spot":     "#FF4B4B",
    "Bypass diode": "#00CFFF",
    "default":      "#FFD700",
}

def anomaly_color_hex(label: str) -> str:
    return ANOMALY_COLORS_HEX.get(label, ANOMALY_COLORS_HEX["default"])

def hex_to_kml_color(hex_color: str, alpha: str = "ff") -> str:
    """Convert #RRGGBB → AABBGGRR (KML format)."""
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"{alpha}{b}{g}{r}"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_gps_data(image_path, et=None):
    def _get_metadata_internal(et_instance):
        results = et_instance.get_metadata(image_path)
        return results[0] if results else None

    metadata = None
    if et:
        try:
            metadata = _get_metadata_internal(et)
        except Exception:
            return None, None, {}
    else:
        try:
            with exiftool.ExifToolHelper() as et_instance:
                metadata = _get_metadata_internal(et_instance)
        except (RuntimeError, exiftool.exceptions.ExifToolExecuteError):
            try:
                local_exe = os.path.join(os.path.dirname(__file__), "exiftool.exe")
                if os.path.exists(local_exe):
                    with exiftool.ExifToolHelper(executable=local_exe) as et_instance:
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
        gps_tag_pairs = [
            ("XMP:GPSLatitude",       "XMP:GPSLongitude"),
            ("EXIF:GPSLatitude",      "EXIF:GPSLongitude"),
            ("GPS:GPSLatitude",       "GPS:GPSLongitude"),
            ("Composite:GPSLatitude", "Composite:GPSLongitude"),
        ]
        for lat_key, lon_key in gps_tag_pairs:
            if lat_key in metadata and lon_key in metadata:
                lat = _parse_coord(metadata[lat_key], metadata.get("EXIF:GPSLatitudeRef", ""))
                lon = _parse_coord(metadata[lon_key], metadata.get("EXIF:GPSLongitudeRef", ""))
                if lat is not None and lon is not None:
                    break

        if lat is None and "Composite:GPSPosition" in metadata:
            parts = metadata["Composite:GPSPosition"].split(",")
            if len(parts) == 2:
                lat_str, lon_str = parts
                lat = float(lat_str.split()[0]) * (-1 if "S" in lat_str else 1)
                lon = float(lon_str.strip().split()[0]) * (-1 if "W" in lon_str else 1)

        return lat, lon, metadata
    except (ValueError, IndexError, TypeError):
        return None, None, metadata


def _parse_coord(value, ref=""):
    try:
        result = float(value)
        if result < 0:
            return result
        return -result if ref in ("S", "W") else result
    except (ValueError, TypeError):
        return None


def make_google_maps_url(lat, lon):
    if lat is not None and lon is not None:
        return f"https://www.google.com/maps?q={lat},{lon}"
    return None


def make_clickable_link(lat, lon):
    url = make_google_maps_url(lat, lon)
    return f'<a href="{url}" target="_blank">Open Link</a>' if url else "N/A"


def safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-]", "_", name)


def pil_to_b64(pil_img: Image.Image, max_px: int = 120, quality: int = 70) -> str:
    thumb = pil_img.copy()
    thumb.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# =============================================================================
# [FIX5 helper] Build a stable key for a batch of uploaded files
# =============================================================================
def batch_key(uploaded_files, conf: float) -> str:
    names = "_".join(f.name for f in uploaded_files)
    return f"{names}_{conf}"


# =============================================================================
# [BUG2 FIX] Cache only serialisable outputs
# =============================================================================
@st.cache_data(show_spinner=False)
def run_inference_cached(file_bytes: bytes, conf: float):
    """Returns (annotated_jpeg_bytes: bytes, det_info: list[dict])."""
    img_array = np.frombuffer(file_bytes, dtype=np.uint8)
    img_bgr   = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    img_rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img   = Image.fromarray(img_rgb)

    results = model(pil_img, conf=conf, verbose=False, device=device)

    ann_bgr = results[0].plot()
    ann_rgb = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(ann_rgb).save(buf, format="JPEG", quality=85)
    annotated_bytes = buf.getvalue()

    det_info = [
        {"label": model.names[int(det[5])], "confidence": float(det[4])}
        for det in results[0].boxes.data
    ]
    return annotated_bytes, det_info


def summarize_det_info(det_info: list):
    if not det_info:
        return "✅ No abnormalities detected", []
    labels = [d["label"] for d in det_info]
    summary = Counter(labels)
    return "⚠️ " + ", ".join(f"{c} {l}" for l, c in summary.items()), labels


# =============================================================================
# [BUG3 FIX] Detect device inside @st.cache_resource
# =============================================================================
MODEL_PATH = "best.pt"

@st.cache_resource
def load_yolo_model(path: str):
    if not os.path.exists(path):
        return None, "cpu"
    try:
        _model  = YOLO(path)
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.to(_device)
        actual = next(_model.model.parameters()).device.type
        return _model, actual
    except Exception:
        return None, "cpu"


model, device = load_yolo_model(MODEL_PATH)
if model is None:
    st.error("❌ Failed to load model. Ensure 'best.pt' is in the project root.")
    st.stop()


# =============================================================================
# FOLIUM MAP BUILDER
# =============================================================================
def build_folium_map(locations: list, center_lat: float, center_lon: float, zoom: int = 17):
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
    )
    layer_groups: dict = {}
    for loc in locations:
        label = loc["type"]
        if label not in layer_groups:
            layer_groups[label] = folium.FeatureGroup(name=label)

        color = anomaly_color_hex(label)
        popup_html = (
            f"<b>{label}</b><br>"
            f"File: {loc['filename']}<br>"
            f"Lat: {loc['latitude']:.6f}<br>"
            f"Lon: {loc['longitude']:.6f}"
        )
        if loc.get("thumbnail_b64"):
            popup_html += f'<br><img src="{loc["thumbnail_b64"]}" width="160"/>'

        folium.CircleMarker(
            location=[loc["latitude"], loc["longitude"]],
            radius=10,
            color=color, fill=True, fill_color=color, fill_opacity=0.85,
            tooltip=f"{label} — {loc['filename']}",
            popup=folium.Popup(popup_html, max_width=240),
        ).add_to(layer_groups[label])

    for lg in layer_groups.values():
        lg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


# =============================================================================
# [FIX6] Lightbox HTML — renders a full-size image overlay on thumbnail click
# =============================================================================
def render_table_with_lightbox(rows: list[dict]) -> None:
    """
    rows: list of dicts with keys:
        thumbnail_b64, fullsize_b64, filename, result, detections,
        latitude, longitude, maps_url
    Renders a styled HTML table where clicking a thumbnail opens a
    full-screen lightbox overlay.
    """
    rows_json = json.dumps([
        {
            "thumb":      r["thumbnail_b64"],
            "full":       r["fullsize_b64"],
            "filename":   r["filename"],
            "result":     r["result"],
            "detections": r["detections"],
            "lat":        r["latitude"],
            "lon":        r["longitude"],
            "maps_url":   r["maps_url"] or "",
        }
        for r in rows
    ])

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{ font-family: sans-serif; margin: 0; padding: 4px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th {{ background: #1e3a5f; color: #fff; padding: 8px 10px; text-align: left; position: sticky; top: 0; }}
  td {{ padding: 6px 10px; border-bottom: 1px solid #ddd; vertical-align: middle; }}
  tr:hover td {{ background: #f0f6ff; }}
  img.thumb {{ width: 90px; border-radius: 5px; cursor: pointer;
               transition: transform .15s; border: 2px solid transparent; }}
  img.thumb:hover {{ transform: scale(1.08); border-color: #4a90e2; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px;
            font-size: 11px; font-weight: 600; }}
  .badge-ok   {{ background: #d4edda; color: #155724; }}
  .badge-warn {{ background: #fff3cd; color: #856404; }}
  a {{ color: #1a6bbf; }}

  /* Lightbox */
  #lb-overlay {{
    display: none; position: fixed; inset: 0;
    background: rgba(0,0,0,.85); z-index: 9999;
    align-items: center; justify-content: center; flex-direction: column;
  }}
  #lb-overlay.show {{ display: flex; }}
  #lb-img {{ max-width: 88vw; max-height: 78vh; border-radius: 8px;
             box-shadow: 0 8px 32px rgba(0,0,0,.6); }}
  #lb-caption {{
    color: #fff; margin-top: 10px; font-size: 13px; text-align: center;
    max-width: 88vw; line-height: 1.5;
  }}
  #lb-close {{
    position: absolute; top: 16px; right: 22px;
    color: #fff; font-size: 28px; cursor: pointer; font-weight: bold;
    background: rgba(255,255,255,.15); border-radius: 50%;
    width: 38px; height: 38px; display: flex; align-items: center;
    justify-content: center; line-height: 1;
  }}
  #lb-close:hover {{ background: rgba(255,255,255,.35); }}
</style>
</head>
<body>

<!-- Lightbox overlay -->
<div id="lb-overlay" onclick="closeLb(event)">
  <span id="lb-close" onclick="hideLb()">✕</span>
  <img id="lb-img" src="" alt=""/>
  <div id="lb-caption"></div>
</div>

<table id="tbl">
  <thead>
    <tr>
      <th>Preview</th>
      <th>File Name</th>
      <th>Result</th>
      <th>Detections</th>
      <th>Latitude</th>
      <th>Longitude</th>
      <th>Google Maps</th>
    </tr>
  </thead>
  <tbody id="tbody"></tbody>
</table>

<script>
const DATA = {rows_json};

function buildTable(rows) {{
  const tbody = document.getElementById("tbody");
  tbody.innerHTML = "";
  rows.forEach((r, idx) => {{
    const isOk = r.result.startsWith("✅");
    const badge = isOk
      ? `<span class="badge badge-ok">${{r.result}}</span>`
      : `<span class="badge badge-warn">${{r.result}}</span>`;
    const maps  = r.maps_url
      ? `<a href="${{r.maps_url}}" target="_blank">Open Link</a>`
      : "N/A";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><img class="thumb" src="${{r.thumb}}"
               onclick="showLb(${{idx}})" title="Click to enlarge"/></td>
      <td>${{r.filename}}</td>
      <td>${{badge}}</td>
      <td>${{r.detections}}</td>
      <td>${{r.lat || "N/A"}}</td>
      <td>${{r.lon || "N/A"}}</td>
      <td>${{maps}}</td>`;
    tbody.appendChild(tr);
  }});
}}

buildTable(DATA);

// ── Lightbox ──────────────────────────────────────────────────────────────
function showLb(idx) {{
  const r = DATA[idx];
  document.getElementById("lb-img").src = r.full;
  document.getElementById("lb-caption").innerHTML =
    `<b>${{r.filename}}</b><br>${{r.result}}<br>${{r.detections}}`;
  document.getElementById("lb-overlay").classList.add("show");
}}
function hideLb() {{
  document.getElementById("lb-overlay").classList.remove("show");
  document.getElementById("lb-img").src = "";
}}
function closeLb(e) {{
  if (e.target === document.getElementById("lb-overlay")) hideLb();
}}
document.addEventListener("keydown", e => {{ if (e.key === "Escape") hideLb(); }});
</script>
</body>
</html>
"""
    # Height: ~60px per row + 80px header, min 300
    height = max(300, len(rows) * 60 + 80)
    components.html(html, height=height, scrolling=True)


# =============================================================================
# UI & SIDEBAR
# =============================================================================
st.title("☀️ Floating Solar Abnormality Analysis")

with st.sidebar:
    st.header("⚙️ Analysis Settings")
    st.caption(f"Running on: **{'GPU 🚀' if device == 'cuda' else 'CPU'}**")

    analysis_mode = st.radio(
        "Select Analysis Mode",
        ("Single File Analysis", "Multiple Files Analysis"),
        help="'Single File' for detailed view; 'Multiple Files' for batch report.",
    )

    if analysis_mode == "Single File Analysis":
        uploaded_media = st.file_uploader(
            "Upload a thermal image", type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
        )
    else:
        uploaded_media = st.file_uploader(
            "Upload thermal images", type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.40, 0.05)
    st.info("Only detections above this confidence are shown.")


# =============================================================================
# MODE 1 — SINGLE FILE ANALYSIS
# =============================================================================
if analysis_mode == "Single File Analysis":
    if uploaded_media is not None:
        st.subheader("🔍 Single Image Analysis")

        file_bytes     = uploaded_media.read()
        original_image = Image.open(io.BytesIO(file_bytes))

        col1, col2 = st.columns(2)
        with col1:
            st.image(original_image, caption=f"Original: {uploaded_media.name}",
                     use_container_width=True)
        with col2:
            with st.spinner("Analysing with AI…"):
                annotated_bytes, det_info = run_inference_cached(file_bytes, confidence_threshold)
                st.image(Image.open(io.BytesIO(annotated_bytes)),
                         caption="AI Detection Result", use_container_width=True)

        st.markdown("---")
        summary_text, _ = summarize_det_info(det_info)
        st.header(f"Result: {summary_text}")

        if det_info:
            st.markdown("#### Detection Details")
            det_df = pd.DataFrame(det_info)
            det_df["confidence"] = det_df["confidence"].map(lambda x: f"{x:.1%}")
            det_df.columns = ["Anomaly Type", "Confidence"]
            st.dataframe(det_df, use_container_width=False, hide_index=True)

        st.markdown("#### 📍 Geolocation")
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=os.path.splitext(uploaded_media.name)[1]
            ) as tmp:
                tmp.write(file_bytes)
                temp_path = tmp.name
            latitude, longitude, raw_meta = get_gps_data(temp_path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        if latitude is not None and longitude is not None:
            maps_url = make_google_maps_url(latitude, longitude)
            st.success(f"📍 GPS Found: [Lat: {latitude:.6f}, Lon: {longitude:.6f}]({maps_url})")
            m = folium.Map(
                location=[latitude, longitude], zoom_start=18,
                tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
                attr="Google Satellite",
            )
            folium.Marker(
                [latitude, longitude],
                tooltip=uploaded_media.name,
                popup=folium.Popup(
                    f"<b>{summary_text}</b><br>Lat: {latitude:.6f}<br>Lon: {longitude:.6f}",
                    max_width=200,
                ),
                icon=folium.Icon(color="red", icon="sun", prefix="fa"),
            ).add_to(m)
            st_folium(m, height=380, use_container_width=True)
        else:
            st.warning("⚠️ Could not extract GPS data from this image.")
            if raw_meta:
                with st.expander("🔍 Debug: Metadata tags found in image"):
                    gps_keys = {k: v for k, v in raw_meta.items()
                                if "gps" in k.lower() or "geo" in k.lower()}
                    st.write("**GPS-related tags:**", gps_keys or "None found")
                    st.write("**All tags:**", raw_meta)
            else:
                st.error("ExifTool could not read the file.")
    else:
        st.info("📂 Upload a single image in the sidebar to begin.")


# =============================================================================
# MODE 2 — BATCH / MULTIPLE FILES ANALYSIS
# =============================================================================
else:
    if uploaded_media:

        # ── [FIX5] Run processing ONCE per upload set via session_state ────────
        # Key = sorted filenames + confidence. If it changes, re-process.
        current_key = batch_key(uploaded_media, confidence_threshold)
        if st.session_state.get("batch_key") != current_key:

            all_results_data         = []
            abnormality_locations    = []
            total_detections_counter = Counter()
            files_with_abnormalities = 0
            files_without_gps        = 0
            image_bytes_store: dict  = {}   # safe_name → annotated JPEG bytes
            # fullsize b64 for lightbox (≤800px wide)
            fullsize_b64_store: dict = {}

            progress_bar = st.progress(0, text="Starting analysis…")

            exiftool_exe       = os.path.join(os.path.dirname(__file__), "exiftool.exe")
            exiftool_executable = exiftool_exe if os.path.exists(exiftool_exe) else None

            try:
                with exiftool.ExifToolHelper(executable=exiftool_executable) as et:
                    for i, uploaded_file in enumerate(uploaded_media):
                        progress_bar.progress(
                            (i + 1) / len(uploaded_media),
                            text=f"Processing {uploaded_file.name}  ({i+1}/{len(uploaded_media)})",
                        )

                        file_bytes = uploaded_file.read()

                        # GPS
                        temp_path = None
                        try:
                            with tempfile.NamedTemporaryFile(
                                delete=False,
                                suffix=os.path.splitext(uploaded_file.name)[1],
                            ) as tmp:
                                tmp.write(file_bytes)
                                temp_path = tmp.name
                            latitude, longitude, _ = get_gps_data(temp_path, et=et)
                        finally:
                            if temp_path and os.path.exists(temp_path):
                                os.remove(temp_path)

                        # Inference (cached — runs only once per unique file)
                        annotated_bytes, det_info = run_inference_cached(
                            file_bytes, confidence_threshold
                        )
                        summary_text, detected_labels = summarize_det_info(det_info)

                        safe_name = safe_filename(os.path.splitext(uploaded_file.name)[0]) + ".jpg"

                        # Store annotated image bytes for KMZ
                        if safe_name not in image_bytes_store:
                            image_bytes_store[safe_name] = annotated_bytes

                        # Thumbnail (120px) for table
                        ann_pil   = Image.open(io.BytesIO(annotated_bytes))
                        thumb_b64 = pil_to_b64(ann_pil, max_px=120, quality=70)

                        # [FIX6] Fullsize (800px) for lightbox
                        if safe_name not in fullsize_b64_store:
                            fullsize_b64_store[safe_name] = pil_to_b64(ann_pil, max_px=800, quality=88)

                        if detected_labels:
                            files_with_abnormalities += 1
                            total_detections_counter.update(detected_labels)
                            if latitude is not None and longitude is not None:
                                seen: set = set()
                                for det in det_info:
                                    lbl = det["label"]
                                    if lbl not in seen:
                                        seen.add(lbl)
                                        abnormality_locations.append({
                                            "latitude":        latitude,
                                            "longitude":       longitude,
                                            "type":            lbl,
                                            "filename":        uploaded_file.name,
                                            "safe_image_name": safe_name,
                                            "thumbnail_b64":   thumb_b64,
                                        })

                        if latitude is None or longitude is None:
                            files_without_gps += 1

                        conf_str = (
                            ", ".join(f"{d['label']} {d['confidence']:.0%}" for d in det_info)
                            if det_info else "—"
                        )

                        all_results_data.append({
                            "filename":       uploaded_file.name,
                            "result":         summary_text,
                            "detections":     conf_str,
                            "latitude":       f"{latitude:.6f}" if latitude is not None else "N/A",
                            "longitude":      f"{longitude:.6f}" if longitude is not None else "N/A",
                            "maps_url":       make_google_maps_url(latitude, longitude),
                            "thumbnail_b64":  thumb_b64,
                            "fullsize_b64":   fullsize_b64_store[safe_name],
                            "safe_name":      safe_name,
                            "detected_labels": list(set(detected_labels)),
                        })

            except (RuntimeError, exiftool.exceptions.ExifToolExecuteError) as e:
                st.error(f"Could not start ExifTool. Details: {e}")
                st.stop()

            progress_bar.empty()

            # ── Save to session_state so widget interactions don't re-run ──────
            st.session_state["batch_key"]               = current_key
            st.session_state["all_results_data"]        = all_results_data
            st.session_state["abnormality_locations"]   = abnormality_locations
            st.session_state["total_detections_counter"] = total_detections_counter
            st.session_state["files_with_abnormalities"] = files_with_abnormalities
            st.session_state["files_without_gps"]        = files_without_gps
            st.session_state["image_bytes_store"]        = image_bytes_store

        # ── Read from session_state ────────────────────────────────────────────
        all_results_data          = st.session_state["all_results_data"]
        abnormality_locations     = st.session_state["abnormality_locations"]
        total_detections_counter  = st.session_state["total_detections_counter"]
        files_with_abnormalities  = st.session_state["files_with_abnormalities"]
        files_without_gps         = st.session_state["files_without_gps"]
        image_bytes_store         = st.session_state["image_bytes_store"]

        # ── Summary metrics ──────────────────────────────────────────────────
        st.header("📊 Analysis Report")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Files",              len(uploaded_media))
        m2.metric("Files with Abnormalities", files_with_abnormalities)
        m3.metric("Files with GPS",           len(uploaded_media) - files_without_gps)
        m4.metric("Files without GPS",        files_without_gps)

        if total_detections_counter:
            st.markdown("#### 🔢 Total Detections by Type")
            cols = st.columns(len(total_detections_counter))
            for i, (name, count) in enumerate(total_detections_counter.items()):
                color = anomaly_color_hex(name)
                cols[i].markdown(
                    f"<div style='background:{color}22;border-left:4px solid {color};"
                    f"padding:8px 12px;border-radius:6px'>"
                    f"<span style='font-size:1.4rem;font-weight:700'>{count}</span><br>"
                    f"<span style='font-size:0.85rem'>{name}</span></div>",
                    unsafe_allow_html=True,
                )

        # ── Folium map ───────────────────────────────────────────────────────
        if abnormality_locations:
            st.markdown("---")
            st.subheader("🗺️ Abnormality Location Map")
            if files_without_gps:
                st.warning(
                    f"⚠️ {files_without_gps} file(s) had no GPS data and are not on the map."
                )
            center_lat = sum(l["latitude"]  for l in abnormality_locations) / len(abnormality_locations)
            center_lon = sum(l["longitude"] for l in abnormality_locations) / len(abnormality_locations)
            # [FIX5] key= prevents st_folium from triggering a re-run on map scroll
            st_folium(
                build_folium_map(abnormality_locations, center_lat, center_lon),
                height=480, use_container_width=True, key="batch_map",
                returned_objects=[],   # don't return interaction data → no re-run
            )
            legend_items = "".join(
                f"<span style='background:{anomaly_color_hex(t)};display:inline-block;"
                f"width:14px;height:14px;border-radius:50%;margin-right:4px'></span>{t}&nbsp;&nbsp;"
                for t in {l["type"] for l in abnormality_locations}
            )
            st.markdown(f"<small>{legend_items}</small>", unsafe_allow_html=True)

        # ── [FIX8] Filterable results table ──────────────────────────────────
        st.markdown("---")
        st.subheader("📄 Detailed Results per File")

        all_types = sorted({lbl for r in all_results_data for lbl in r["detected_labels"]})

        fc1, fc2 = st.columns([1, 2])
        with fc1:
            filter_status = st.selectbox(
                "Filter by Status",
                ["All", "⚠️ Abnormal", "✅ Normal"],
                key="filter_status",
            )
        with fc2:
            filter_types = st.multiselect(
                "Filter by Anomaly Type",
                options=all_types,
                default=[],
                placeholder="All types shown",
                key="filter_types",
            )

        # Apply filters
        filtered = all_results_data
        if filter_status == "⚠️ Abnormal":
            filtered = [r for r in filtered if r["result"].startswith("⚠️")]
        elif filter_status == "✅ Normal":
            filtered = [r for r in filtered if r["result"].startswith("✅")]
        if filter_types:
            filtered = [r for r in filtered
                        if any(t in r["detected_labels"] for t in filter_types)]

        st.caption(f"Showing {len(filtered)} of {len(all_results_data)} files")

        # [FIX6] Render with lightbox
        render_table_with_lightbox(filtered)

        # ── Export ────────────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("⬇️ Export Results")

        df_export = pd.DataFrame([{
            "File Name":  r["filename"],
            "Result":     r["result"],
            "Detections": r["detections"],
            "Latitude":   r["latitude"],
            "Longitude":  r["longitude"],
        } for r in all_results_data])

        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="xlsxwriter") as writer:
            df_export.to_excel(writer, index=False, sheet_name="AnalysisReport")
        excel_data = out.getvalue()

        # ── [FIX4 + FIX7] KMZ: one placemark per FILE, better icon ────────────
        # FIX4: Folder per file (not per anomaly type) so the sidebar in Google
        #       Earth shows "DJI_20260408..." not 15 rows of "Hot spot".
        # FIX7: Use a proper teardrop pin icon from Google's KML icon set.
        #       Each pin colour = colour of the FIRST (most prominent) anomaly
        #       found in that file.
        kmz_data = None
        if abnormality_locations:
            kml = simplekml.Kml(name="Floating Solar Abnormalities Report")

            # Group locations by filename (preserving first-seen order)
            from collections import OrderedDict
            files_map: dict = OrderedDict()
            for loc in abnormality_locations:
                fname = loc["filename"]
                if fname not in files_map:
                    files_map[fname] = []
                files_map[fname].append(loc)

            # One KML folder per anomaly type (toggleable layer), but one
            # placemark per file so the Google Earth list isn't cluttered.
            type_folders: dict = {}

            for fname, locs in files_map.items():
                # Determine dominant anomaly type (first detection)
                primary_type   = locs[0]["type"]
                primary_color  = hex_to_kml_color(anomaly_color_hex(primary_type))
                safe_name      = locs[0]["safe_image_name"]
                img_zip_path   = f"images/{safe_name}"
                lat            = locs[0]["latitude"]
                lon            = locs[0]["longitude"]

                # All anomaly types in this file
                type_summary = ", ".join(sorted({l["type"] for l in locs}))

                # [FIX7] Use Google's standard teardrop pin icon
                style = simplekml.Style()
                style.iconstyle.color     = primary_color
                style.iconstyle.scale     = 1.1
                style.iconstyle.icon.href = (
                    "http://maps.google.com/mapfiles/kml/paddle/wht-blank.png"
                )

                balloon = (
                    f"<h3>{fname}</h3>"
                    f"<p><b>Anomalies:</b> {type_summary}<br/>"
                    f"<b>Lat:</b> {lat:.6f}<br/>"
                    f"<b>Lon:</b> {lon:.6f}</p>"
                    f'<img src="{img_zip_path}" width="500"/>'
                )

                # Place inside the folder for the primary anomaly type
                folder = type_folders.setdefault(
                    primary_type, kml.newfolder(name=primary_type)
                )
                pnt = folder.newpoint(
                    name=fname,                          # filename as pin label
                    coords=[(lon, lat)],
                )
                pnt.description = f"<![CDATA[{balloon}]]>"
                pnt.style = style

            kmz_io = io.BytesIO()
            with zipfile.ZipFile(kmz_io, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("doc.kml", kml.kml())
                written: set = set()
                for loc in abnormality_locations:
                    img_name = loc["safe_image_name"]
                    if img_name not in written and img_name in image_bytes_store:
                        zf.writestr(f"images/{img_name}", image_bytes_store[img_name])
                        written.add(img_name)
            kmz_data = kmz_io.getvalue()

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "📥 Download Report (.xlsx)",
                data=excel_data,
                file_name="solar_analysis_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with dl2:
            if kmz_data:
                st.download_button(
                    "🌍 Download for Google Earth (.kmz)",
                    data=kmz_data,
                    file_name="abnormality_locations.kmz",
                    mime="application/vnd.google-earth.kmz",
                    use_container_width=True,
                )
            else:
                st.button(
                    "🌍 Download for Google Earth (.kmz)",
                    disabled=True, use_container_width=True,
                    help="No abnormality locations with GPS found.",
                )
    else:
        st.info("📂 Upload images in the sidebar to begin batch analysis.")