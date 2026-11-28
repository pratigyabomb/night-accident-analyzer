
# Dataset Documentation

## 1. Dataset Name
SYNDCAR – Synthetic Vehicle Damage Detection Dataset

## 2. Dataset Overview

The dataset is used in the Night Accident Analyzer project for vehicle damage detection and vehicle part annotation.

The dataset contains 245 images with two separate annotation sets:
- Vehicle damage annotations
- Vehicle parts annotations

## 3. Dataset Statistics

| Component | Count |
|---|---:|
| Total Images | 245 |
| Damage Label Files | 245 |
| Vehicle Parts Label Files | 245 |
| Damage Classes | 4 |
| Vehicle Parts Classes | 28 |

## 4. Vehicle Damage Classes

The damage detection model uses the following four classes:

| Class ID | Damage Class |
|---|---|
| 0 | Broken_Glass |
| 1 | Cracks |
| 2 | Scratches |
| 3 | Broken_Lights |

Damage annotation statistics:

| Damage Class | Annotations |
|---|---:|
| Broken_Glass | 321 |
| Cracks | 321 |
| Scratches | 352 |
| Broken_Lights | 301 |
| Total | 1295 |

## 5. Vehicle Parts Annotation

The dataset also contains a separate annotation set with 28 vehicle-part classes.

These include:
- Windows
- Doors
- Roof
- Wheels
- Windshields
- Mirrors
- Lights
- Panels

The 28-class annotation set is separate from the four-class damage detection model.

## 6. Dataset Structure

```text
SYNDCAR/
├── images/
├── labels_damage/
├── labels_parts/
├── data_damage.yaml
└── data_parts.yaml
```

## 7. Annotation Format

The dataset uses YOLO object detection annotation format.

Each annotation contains:
- Class ID
- Normalized bounding box center X
- Normalized bounding box center Y
- Normalized bounding box width
- Normalized bounding box height

## 8. Model Training

The damage detection dataset was used to train a custom YOLOv8n model.

- Epochs: 30
- Batch Size: 8
- Image Size: 640
- Number of Classes: 4

## 9. Dataset Availability

The original dataset archive is maintained separately from this GitHub repository.

Dataset access can be provided subject to the dataset's sharing permissions.

## 10. Purpose

The dataset supports the development of an AI-based vehicle damage detection system, particularly for nighttime accident image analysis.
