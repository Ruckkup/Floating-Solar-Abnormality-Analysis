import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os

# --- การตั้งค่า (มุมมอง UX/UI) ---
st.set_page_config(page_title="AI วิเคราะห์ภาพความร้อน Floating Solar", layout="wide")
st.title("☀️ AI วิเคราะห์ความผิดปกติ Floating Solar")
st.write("อัปโหลดภาพถ่ายความร้อน (Thermal Image) เพื่อให้ AI ตรวจจับจุดที่อาจมีความผิดปกติ")

# --- โหลดโมเดล (มุมมอง Programmer) ---
# วางไฟล์ best.pt ของคุณไว้ในโฟลเดอร์เดียวกับ app.py หรือระบุ Path ให้ถูกต้อง
MODEL_PATH = '../04_model/best.pt'

# ตรวจสอบว่าไฟล์โมเดลมีอยู่จริงหรือไม่
if not os.path.exists(MODEL_PATH):
    st.error(f"ไม่พบไฟล์โมเดลที่: {MODEL_PATH}")
    st.stop()


# โหลดโมเดลเพียงครั้งเดียวเพื่อประสิทธิภาพ
@st.cache_resource
def load_model(path):
    return YOLO(path)


model = load_model(MODEL_PATH)

# --- ส่วนของ Interface (มุมมอง UX/UI) ---
uploaded_file = st.file_uploader("เลือกไฟล์ภาพ...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # แสดงภาพที่อัปโหลด
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="ภาพที่อัปโหลด", use_column_width=True)

    # ปุ่มสำหรับเริ่มการวิเคราะห์
    if st.button("🚀 เริ่มการวิเคราะห์"):
        with st.spinner('AI กำลังวิเคราะห์ภาพ...'):
            # ทำการ Predict ด้วยโมเดล YOLO
            results = model(image)

            # ดึงภาพผลลัพธ์ที่มี Bounding Box
            result_plot = results[0].plot()  # .plot() จะวาด box ลงบนภาพให้เลย
            result_image = Image.fromarray(result_plot[..., ::-1])  # แปลงสี BGR to RGB

        with col2:
            st.image(result_image, caption="ผลการวิเคราะห์โดย AI", use_column_width=True)

        # แสดงรายละเอียดผลลัพธ์ (เบื้องต้น)
        st.subheader("รายละเอียดที่ตรวจพบ:")
        detections = results[0].boxes.data
        if len(detections) == 0:
            st.success("ไม่พบความผิดปกติที่ชัดเจนในภาพนี้")
        else:
            for i, det in enumerate(detections):
                label = model.names[int(det[5])]
                confidence = float(det[4])
                st.write(f"- จุดที่ {i + 1}: **{label}** (ความมั่นใจ: {confidence:.2%})")