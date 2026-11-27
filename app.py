
import os
import io
import tempfile
from collections import Counter

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage, Table, TableStyle
)

st.set_page_config(
    page_title="Night Accident Analyzer",
    page_icon="🚗",
    layout="wide"
)

@st.cache_resource
def load_models():
    damage_model = YOLO("best.pt")
    vehicle_model = YOLO("yolov8n.pt")
    return vehicle_model, damage_model


def enhance_night_image(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)
    enhanced_lab = cv2.merge((enhanced_l, a, b))
    enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    gamma = 0.8
    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype("uint8")

    return cv2.LUT(enhanced, table)


def detect_vehicles(image, model):
    results = model.predict(
        source=image,
        conf=0.40,
        iou=0.45,
        verbose=False
    )

    annotated = cv2.cvtColor(
        results[0].plot(),
        cv2.COLOR_BGR2RGB
    )

    classes = {
        2: "Car",
        3: "Motorcycle",
        5: "Bus",
        7: "Truck"
    }

    vehicle_info = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])

        if class_id in classes:
            vehicle_info.append({
                "vehicle": classes[class_id],
                "confidence": round(float(box.conf[0]) * 100, 2)
            })

    return annotated, vehicle_info


def detect_vehicle_damage(image, model):
    results = model.predict(
        source=image,
        conf=0.25,
        iou=0.45,
        verbose=False
    )

    annotated = cv2.cvtColor(
        results[0].plot(),
        cv2.COLOR_BGR2RGB
    )

    damage_info = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])

        damage_info.append({
            "damage": model.names[class_id],
            "confidence": round(float(box.conf[0]) * 100, 2)
        })

    return annotated, damage_info


def create_pdf_report(
    original, enhanced, vehicle_image, damage_image,
    vehicle_info, damage_info
):
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(
        "NIGHT ACCIDENT ANALYSIS REPORT",
        styles["Title"]
    ))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Vehicle Detection", styles["Heading2"]))
    vehicle_counts = Counter(x["vehicle"] for x in vehicle_info)

    vehicle_data = [["Vehicle", "Count"]]
    for name, count in vehicle_counts.items():
        vehicle_data.append([name, str(count)])

    if len(vehicle_data) == 1:
        vehicle_data.append(["No vehicles detected", "0"])

    story.append(Table(vehicle_data))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Vehicle Damage Detection", styles["Heading2"]))
    damage_counts = Counter(x["damage"] for x in damage_info)

    damage_data = [["Damage Type", "Count"]]
    for name in ["Broken_Glass", "Cracks", "Scratches", "Broken_Lights"]:
        damage_data.append([name.replace("_", " "), str(damage_counts.get(name, 0))])

    story.append(Table(damage_data))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Detection Confidence", styles["Heading2"]))

    confidence_data = [["Damage", "Confidence"]]
    for item in damage_info:
        confidence_data.append([
            item["damage"].replace("_", " "),
            f'{item["confidence"]}%'
        ])

    if len(confidence_data) == 1:
        confidence_data.append(["No damage detections", "-"])

    story.append(Table(confidence_data))
    story.append(Spacer(1, 15))

    def add_image(title, image_array):
        story.append(Paragraph(title, styles["Heading2"]))

        image_buffer = io.BytesIO()
        Image.fromarray(image_array).save(
            image_buffer,
            format="JPEG",
            quality=65,
            optimize=True
        )
        image_buffer.seek(0)

        story.append(PDFImage(
            image_buffer,
            width=4.8 * inch,
            height=3.4 * inch,
            kind="proportional"
        ))
        story.append(Spacer(1, 10))

    add_image("Original Image", original)
    add_image("Enhanced Night Image", enhanced)
    add_image("Vehicle Detection", vehicle_image)
    add_image("Damage Detection", damage_image)

    story.append(Paragraph(
        "Disclaimer: This automated research assessment identifies "
        "visible vehicles and possible damage. It does not determine "
        "accident severity, cause, or liability.",
        styles["Italic"]
    ))

    doc.build(story)
    buffer.seek(0)

    return buffer.getvalue()


st.title("🚗 Night Accident Analyzer")
st.write(
    "Enhance night accident images, detect vehicles, "
    "identify visible vehicle damage, and generate a PDF report."
)

uploaded_file = st.file_uploader(
    "Upload an accident image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    original = Image.open(uploaded_file).convert("RGB")
    original = np.array(original)

    st.image(original, caption="Uploaded Accident Image", width="stretch")

    if st.button("Analyze Accident", type="primary"):
        try:
            with st.spinner("Loading models and analyzing image..."):
                vehicle_model, damage_model = load_models()

                enhanced = enhance_night_image(original)

                vehicle_image, vehicle_info = detect_vehicles(
                    enhanced, vehicle_model
                )

                damage_image, damage_info = detect_vehicle_damage(
                    enhanced, damage_model
                )

                pdf_bytes = create_pdf_report(
                    original,
                    enhanced,
                    vehicle_image,
                    damage_image,
                    vehicle_info,
                    damage_info
                )

            st.success("Analysis completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.image(enhanced, caption="Enhanced Night Image", width="stretch")
                st.image(vehicle_image, caption="Vehicle Detection", width="stretch")

            with col2:
                st.image(damage_image, caption="Vehicle Damage Detection", width="stretch")

            st.subheader("Vehicle Detection Results")
            st.write("Total vehicles detected:", len(vehicle_info))
            st.write(dict(Counter(x["vehicle"] for x in vehicle_info)))

            st.subheader("Vehicle Damage Results")
            st.write("Total damage detections:", len(damage_info))
            st.write(dict(Counter(x["damage"] for x in damage_info)))

            if damage_info:
                st.dataframe(damage_info, use_container_width=True)

            st.warning(
                "This experimental system does not determine accident "
                "severity, cause, or liability. Results require human verification."
            )

            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name="Night_Accident_Analysis_Report.pdf",
                mime="application/pdf"
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")
