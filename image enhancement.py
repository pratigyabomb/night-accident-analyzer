import cv2
import numpy as np

def enhance_image(image):
    # Convert image from BGR to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Split LAB channels
    l, a, b = cv2.split(lab)

    # Apply CLAHE on L channel
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    # Merge channels
    enhanced_lab = cv2.merge((enhanced_l, a, b))

    # Convert back to BGR
    clahe_image = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    # Apply Gamma Correction
    gamma = 0.8
    gamma_corrected = np.array(
        255 * (clahe_image / 255.0) ** gamma,
        dtype=np.uint8
    )

    return gamma_corrected
