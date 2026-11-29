import io
import uuid
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
import streamlit as st
from PIL import Image as PILImage
from ultralytics import YOLO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether
)


# ==================================================
# STREAMLIT CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Night Accident Analyzer",
    page_icon="🚗",
    layout="wide"
)


# ==================================================
# LOAD YOLO MODELS
# ==================================================

@st.cache_resource
def load_models():

    damage_model = YOLO("best.pt")
    vehicle_model = YOLO("yolov8n.pt")

    return vehicle_model, damage_model


# ==================================================
# NIGHT IMAGE ENHANCEMENT
# ==================================================

def enhance_night_image(image):

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    gamma = 0.8

    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype("uint8")

    return cv2.LUT(
        enhanced,
        table
    )


# ==================================================
# VEHICLE DETECTION
# ==================================================

def detect_vehicles(image, model):

    results = model.predict(
        source=image,
        conf=0.40,
        iou=0.45,
        imgsz=640,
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
                "confidence": round(
                    float(box.conf[0]) * 100, 2
                )
            })

    return annotated, vehicle_info


# ==================================================
# IMPROVED VEHICLE DAMAGE DETECTION
# ==================================================

def detect_vehicle_damage(image, model):

    results = model.predict(
        source=image,
        conf=0.15,
        iou=0.40,
        imgsz=960,
        max_det=300,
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
            "confidence": round(
                float(box.conf[0]) * 100, 2
            )
        })

    return annotated, damage_info


# ==================================================
# PROFESSIONAL PDF REPORT GENERATOR
# ==================================================

def create_pdf_report(
    original,
    enhanced,
    vehicle_image,
    damage_image,
    vehicle_info,
    damage_info
):

    buffer = io.BytesIO()

    report_id = (
        "NAA-" + uuid.uuid4().hex[:8].upper()
    )

    generated_date = datetime.now().strftime(
        "%d %B %Y"
    )

    generated_time = datetime.now().strftime(
        "%I:%M:%S %p"
    )

    page_width, page_height = A4

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=58,
        bottomMargin=48
    )

    styles = getSampleStyleSheet()

    report_title = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=24,
        leading=30,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=8
    )

    subtitle = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=15,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=18
    )

    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=19,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=9
    )

    body = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceAfter=7
    )

    story = []

    # --------------------------------------------------
    # TABLE STYLING
    # --------------------------------------------------

    def style_table(table):

        table.setStyle(TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#17365D")
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (
                "FONTNAME",
                (0, 1),
                (-1, -1),
                "Helvetica"
            ),

            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#CBD5E1")
            ),

            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#F1F5F9")
                ]
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "ALIGN",
                (1, 0),
                (-1, -1),
                "CENTER"
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            )

        ]))

        return table

    # --------------------------------------------------
    # HEADER AND FOOTER
    # --------------------------------------------------

    def draw_page(canvas, document):

        canvas.saveState()

        canvas.setStrokeColor(
            colors.HexColor("#CBD5E1")
        )

        canvas.line(
            42,
            page_height - 40,
            page_width - 42,
            page_height - 40
        )

        canvas.setFont(
            "Helvetica-Bold",
            8
        )

        canvas.setFillColor(
            colors.HexColor("#17365D")
        )

        canvas.drawString(
            42,
            page_height - 30,
            "NIGHT ACCIDENT ANALYZER"
        )

        canvas.setFont(
            "Helvetica",
            8
        )

        canvas.drawRightString(
            page_width - 42,
            page_height - 30,
            "REPORT: " + report_id
        )

        canvas.line(
            42,
            36,
            page_width - 42,
            36
        )

        canvas.drawString(
            42,
            23,
            "AI-Assisted Vehicle and Damage Assessment"
        )

        canvas.drawRightString(
            page_width - 42,
            23,
            f"Page {document.page}"
        )

        canvas.restoreState()

    # --------------------------------------------------
    # IMAGE HELPER
    # --------------------------------------------------

    def add_report_image(title, image_array):

        image_buffer = io.BytesIO()

        PILImage.fromarray(
            image_array
        ).convert("RGB").save(
            image_buffer,
            format="JPEG",
            quality=85
        )

        image_buffer.seek(0)

        pil_image = PILImage.open(
            image_buffer
        )

        img_width, img_height = pil_image.size

        max_width = 6.2 * inch
        max_height = 3.35 * inch

        scale = min(
            max_width / img_width,
            max_height / img_height
        )

        report_image = PDFImage(
            image_buffer,
            width=img_width * scale,
            height=img_height * scale
        )

        report_image.hAlign = "CENTER"

        return KeepTogether([
            Paragraph(
                title,
                section_heading
            ),
            report_image,
            Spacer(1, 12)
        ])

    # ==================================================
    # PAGE 1: SUMMARY
    # ==================================================

    story.append(
        Spacer(1, 35)
    )

    story.append(
        Paragraph(
            "NIGHT ACCIDENT",
            report_title
        )
    )

    story.append(
        Paragraph(
            "ANALYSIS REPORT",
            report_title
        )
    )

    story.append(
        Paragraph(
            "AI-Assisted Vehicle Detection and Visible Damage Assessment",
            subtitle
        )
    )

    metadata = [
        ["REPORT ID", report_id],
        ["GENERATED DATE", generated_date],
        ["GENERATED TIME", generated_time],
        ["TOTAL VEHICLES", str(len(vehicle_info))],
        ["TOTAL DAMAGE DETECTIONS", str(len(damage_info))]
    ]

    metadata_table = Table(
        metadata,
        colWidths=[
            2.5 * inch,
            3.8 * inch
        ]
    )

    metadata_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#E8EEF6")
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (0, -1),
                colors.HexColor("#17365D")
            ),

            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),

            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#CBD5E1")
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                10
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                10
            )

        ])
    )

    story.append(metadata_table)

    story.append(
        Paragraph(
            "1. Executive Summary",
            section_heading
        )
    )

    story.append(
        Paragraph(
            f"The uploaded accident image was processed using "
            f"night image enhancement, vehicle detection and "
            f"vehicle damage detection. The system identified "
            f"<b>{len(vehicle_info)} vehicle(s)</b> and "
            f"<b>{len(damage_info)} possible damage instance(s)</b>. "
            f"The following sections present the model predictions "
            f"and visual evidence.",
            body
        )
    )

    # VEHICLE RESULTS

    story.append(
        Paragraph(
            "2. Vehicle Detection Results",
            section_heading
        )
    )

    vehicle_counts = Counter(
        x["vehicle"] for x in vehicle_info
    )

    vehicle_data = [
        ["Vehicle Type", "Count", "Average Confidence"]
    ]

    if vehicle_info:

        for name, count in vehicle_counts.items():

            scores = [
                x["confidence"]
                for x in vehicle_info
                if x["vehicle"] == name
            ]

            vehicle_data.append([
                name,
                str(count),
                f"{sum(scores) / len(scores):.2f}%"
            ])

    else:

        vehicle_data.append([
            "No vehicles detected",
            "0",
            "-"
        ])

    story.append(
        style_table(
            Table(
                vehicle_data,
                colWidths=[
                    2.5 * inch,
                    1.3 * inch,
                    2.5 * inch
                ]
            )
        )
    )

    # DAMAGE RESULTS

    story.append(
        Paragraph(
            "3. Vehicle Damage Detection Results",
            section_heading
        )
    )

    damage_counts = Counter(
        x["damage"] for x in damage_info
    )

    damage_data = [
        ["Damage Type", "Count", "Average Confidence"]
    ]

    damage_classes = [
        "Broken_Glass",
        "Cracks",
        "Scratches",
        "Broken_Lights"
    ]

    for name in damage_classes:

        matching = [
            x for x in damage_info
            if x["damage"] == name
        ]

        confidence = "-"

        if matching:

            confidence = (
                f"{sum(x['confidence'] for x in matching) / len(matching):.2f}%"
            )

        damage_data.append([
            name.replace("_", " "),
            str(damage_counts.get(name, 0)),
            confidence
        ])

    story.append(
        style_table(
            Table(
                damage_data,
                colWidths=[
                    2.5 * inch,
                    1.3 * inch,
                    2.5 * inch
                ]
            )
        )
    )

    # ==================================================
    # PAGE 2: INDIVIDUAL CONFIDENCE
    # ==================================================

    story.append(PageBreak())

    story.append(
        Paragraph(
            "4. Individual Detection Confidence",
            section_heading
        )
    )

    story.append(
        Paragraph(
            "Confidence values represent the model's scores "
            "for individual detections. They are not probabilities "
            "that the damage is genuine.",
            body
        )
    )

    vehicle_confidence_data = [
        ["S. No.", "Vehicle Type", "Confidence"]
    ]

    if vehicle_info:

        for index, item in enumerate(
            vehicle_info,
            start=1
        ):

            vehicle_confidence_data.append([
                str(index),
                item["vehicle"],
                f'{item["confidence"]:.2f}%'
            ])

    else:

        vehicle_confidence_data.append([
            "-", "No detections", "-"
        ])

    story.append(
        Paragraph(
            "4.1 Vehicle Confidence",
            section_heading
        )
    )

    story.append(
        style_table(
            Table(
                vehicle_confidence_data,
                colWidths=[
                    0.8 * inch,
                    3 * inch,
                    2.5 * inch
                ]
            )
        )
    )

    damage_confidence_data = [
        ["S. No.", "Damage Type", "Confidence"]
    ]

    if damage_info:

        for index, item in enumerate(
            damage_info,
            start=1
        ):

            damage_confidence_data.append([
                str(index),
                item["damage"].replace("_", " "),
                f'{item["confidence"]:.2f}%'
            ])

    else:

        damage_confidence_data.append([
            "-", "No damage detected", "-"
        ])

    story.append(
        Paragraph(
            "4.2 Damage Confidence",
            section_heading
        )
    )

    story.append(
        style_table(
            Table(
                damage_confidence_data,
                colWidths=[
                    0.8 * inch,
                    3 * inch,
                    2.5 * inch
                ]
            )
        )
    )

    # ==================================================
    # PAGE 3: IMAGE PROCESSING
    # ==================================================

    story.append(PageBreak())

    story.append(
        Paragraph(
            "5. Image Processing Evidence",
            section_heading
        )
    )

    story.append(
        Paragraph(
            "Comparison of the original input and enhanced night image.",
            body
        )
    )

    story.append(
        add_report_image(
            "5.1 Original Uploaded Image",
            original
        )
    )

    story.append(
        add_report_image(
            "5.2 Enhanced Night Image",
            enhanced
        )
    )

    # ==================================================
    # PAGE 4: DETECTION IMAGES
    # ==================================================

    story.append(PageBreak())

    story.append(
        Paragraph(
            "6. Detection Visualizations",
            section_heading
        )
    )

    story.append(
        add_report_image(
            "6.1 Vehicle Detection Output",
            vehicle_image
        )
    )

    story.append(
        add_report_image(
            "6.2 Vehicle Damage Detection Output",
            damage_image
        )
    )

    # DISCLAIMER

    story.append(
        Paragraph(
            "7. Important Disclaimer",
            section_heading
        )
    )

    story.append(
        Paragraph(
            "<b>Research prototype:</b> This report contains "
            "automated predictions based on visible image content. "
            "The model may produce false positives or miss actual "
            "damage. All findings require human verification. "
            "This system does not determine accident severity, "
            "cause, fault, legal liability, repair cost or insurance "
            "eligibility. It is not an official police, forensic "
            "or insurance assessment.",
            body
        )
    )

    # GENERATE PDF

    doc.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page
    )

    buffer.seek(0)

    return buffer.getvalue()


# ==================================================
# MAIN APPLICATION
# ==================================================

st.title("🚗 Night Accident Analyzer")

st.write(
    "Enhance night accident images, detect vehicles, "
    "identify visible vehicle damage, and generate "
    "a professional PDF report."
)

uploaded_file = st.file_uploader(
    "Upload an accident image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        original = PILImage.open(
            uploaded_file
        ).convert("RGB")

        original = np.array(original)

        st.image(
            original,
            caption="Uploaded Accident Image",
            width="stretch"
        )

        if st.button(
            "Analyze Accident",
            type="primary"
        ):

            with st.spinner(
                "Loading models and analyzing image..."
            ):

                vehicle_model, damage_model = load_models()

                enhanced = enhance_night_image(
                    original
                )

                # VEHICLES: ENHANCED IMAGE

                vehicle_image, vehicle_info = detect_vehicles(
                    enhanced,
                    vehicle_model
                )

                # DAMAGE DETECTION ON ORIGINAL IMAGE

                damage_image, damage_info = detect_vehicle_damage(
                    original,
                    damage_model
                )

                # TEMPORARY DIAGNOSTIC:
                # Compare original/enhanced images and two confidence thresholds.
                # The 5% threshold is for diagnosis only, not a recommended setting.

                test_cases = [
                    ("Original - 15%", original, 0.15),
                    ("Enhanced - 15%", enhanced, 0.15),
                    ("Original - 5% (diagnostic only)", original, 0.05)
                ]

                diagnostic_results = {}

                for label, test_image, threshold in test_cases:

                    prediction = damage_model.predict(
                        source=test_image,
                        conf=threshold,
                        iou=0.40,
                        imgsz=960,
                        max_det=300,
                        verbose=False
                    )[0]

                    detections = []

                    for box in prediction.boxes:
                        class_id = int(box.cls[0])

                        detections.append({
                            "damage": damage_model.names[class_id],
                            "confidence": round(
                                float(box.conf[0]) * 100, 2
                            )
                        })

                    diagnostic_results[label] = detections


                pdf_bytes = create_pdf_report(
                    original,
                    enhanced,
                    vehicle_image,
                    damage_image,
                    vehicle_info,
                    damage_info
                )

            st.success(
                "Analysis and PDF report generated successfully!"
            )

            st.subheader("Damage Detection Diagnostic")
            st.caption(
                "The 5% confidence test is diagnostic only and may include false positives."
            )
            st.json(diagnostic_results)

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    enhanced,
                    caption="Enhanced Night Image",
                    width="stretch"
                )

                st.image(
                    vehicle_image,
                    caption="Vehicle Detection",
                    width="stretch"
                )

            with col2:

                st.image(
                    damage_image,
                    caption="Vehicle Damage Detection",
                    width="stretch"
                )

            st.subheader("Vehicle Detection Results")

            st.write(
                "Total vehicles detected:",
                len(vehicle_info)
            )

            st.write(
                dict(
                    Counter(
                        x["vehicle"]
                        for x in vehicle_info
                    )
                )
            )

            st.subheader("Vehicle Damage Results")

            st.write(
                "Total damage detections:",
                len(damage_info)
            )

            st.write(
                dict(
                    Counter(
                        x["damage"]
                        for x in damage_info
                    )
                )
            )

            if vehicle_info:

                st.subheader(
                    "Vehicle Confidence Scores"
                )

                st.dataframe(
                    vehicle_info,
                    use_container_width=True
                )

            if damage_info:

                st.subheader(
                    "Damage Confidence Scores"
                )

                st.dataframe(
                    damage_info,
                    use_container_width=True
                )

            st.warning(
                "This experimental AI system does not determine "
                "accident severity, cause, fault or liability. "
                "All detections require human verification."
            )

            st.download_button(
                label="📄 Download Professional PDF Report",
                data=pdf_bytes,
                file_name="Night_Accident_Analysis_Report.pdf",
                mime="application/pdf"
            )

    except Exception as error:

        st.error(
            f"Analysis failed: {error}"
        )
