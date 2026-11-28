
# Model Training Report

## 1. Project Overview
Night Accident Analyzer is an AI-based application designed to detect vehicles and identify vehicle damage in nighttime accident images.

## 2. Dataset Information

The custom vehicle damage detection model was trained using the SYNDCAR YOLO dataset.

- Total images: 245
- Total damage annotations: 1295
- Empty annotation files: 14
- Invalid annotation lines: 0

### Damage Classes

| Class | Annotations |
|---|---:|
| Broken_Glass | 321 |
| Cracks | 321 |
| Scratches | 352 |
| Broken_Lights | 301 |

## 3. Model Architecture

- Framework: Ultralytics YOLOv8
- Task: Object Detection
- Model: Custom-trained YOLOv8
- Output weights: best.pt

## 4. Image Enhancement

The application uses two image enhancement techniques:

1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
2. Gamma Correction

These techniques improve image visibility under low-light conditions.

## 5. Detection Methodology

The system follows these steps:

1. Upload a nighttime accident image.
2. Apply CLAHE and Gamma Correction.
3. Detect vehicles using YOLOv8.
4. Detect vehicle damage using the custom-trained YOLOv8 model.
5. Display detection results.
6. Generate an accident analysis PDF report.

## 6. Model Evaluation

The model is evaluated using:

- Precision
- Recall
- mAP@50
- mAP@50-95
- Confusion Matrix

Actual training metrics and evaluation graphs will be added after collecting the final training results.

## 7. Limitations

- Detection accuracy depends on image quality.
- Extremely dark or blurry images may affect predictions.
- Small or partially hidden damage may not be detected correctly.

## 8. Conclusion

The project combines image enhancement and deep learning-based object detection to assist in identifying vehicle damage in nighttime accident images.
