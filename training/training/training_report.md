# Model Training Report — Night Accident Analyzer

## 1. Project Overview

Night Accident Analyzer is an AI-based application designed to analyze vehicle damage in accident images. It enhances images, detects vehicles, identifies visible damage, and generates a PDF report.

## 2. Dataset Information

- Dataset: SYNDCAR Synthetic Vehicle Damage Detection Dataset
- Total images: 245
- Total damage annotations: 1,295
- Empty annotation files: 14
- Invalid annotation lines: 0

### Damage Classes

| Class | Annotations |
|---|---:|
| Broken_Glass | 321 |
| Cracks | 321 |
| Scratches | 352 |
| Broken_Lights | 301 |
| **Total** | **1,295** |

## 3. Dataset Split

The dataset was divided using a group-based split:

- Training images: 190
- Validation images: 47
- Testing images: 8

The test set is very small, so its results should be interpreted cautiously.

## 4. Model Architecture

The application uses two YOLOv8 models:

- Vehicle Detection: Pretrained YOLOv8n
- Damage Detection: Custom-trained YOLOv8n (Model 2)

The final custom damage detection weights are saved as `best.pt`.

## 5. Model 2 Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Task | Object Detection |
| Image Size | 640 × 640 |
| Maximum Epochs | 100 |
| Actual Epochs Completed | 98 |
| Batch Size | 8 |
| Optimizer | Auto |
| Random Seed | 42 |
| Training Images | 190 |
| Validation Images | 47 |
| Test Images | 8 |

Training stopped after 98 epochs through early stopping.

## 6. Validation Results

The final model achieved the following validation metrics:

| Metric | Score |
|---|---:|
| Precision | 0.619 |
| Recall | 0.560 |
| mAP@50 | 0.570 |
| mAP@50–95 | 0.301 |

The best validation mAP@50 was 57.07%, achieved at epoch 79.

## 7. Image Enhancement

The application uses:

- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Gamma Correction

These techniques improve image contrast and brightness before detection.

## 8. Application Workflow

1. User uploads an accident image.
2. CLAHE and Gamma Correction enhance the image.
3. Pretrained YOLOv8 detects vehicles.
4. Custom-trained YOLOv8 detects vehicle damage.
5. Detection results are displayed.
6. A PDF report is generated.

## 9. Limitations

- The dataset is relatively small.
- The test set contains only 8 images, which is insufficient for a reliable generalization estimate.
- Small, blurred, or partially hidden damage may not be detected correctly.
- Detection performance varies with image quality and lighting conditions.
- Broken Glass and Cracks require further improvement.

## 10. Conclusion

The project implements a vehicle damage detection pipeline using image enhancement and YOLOv8. Model 2 is used as the final custom damage detection model. The application combines vehicle detection, damage identification, and PDF report generation to support accident image analysis.
