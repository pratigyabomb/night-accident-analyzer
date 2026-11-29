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
