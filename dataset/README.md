
# Dataset Documentation

## Dataset Name
SYNDCAR YOLO – Vehicle Damage Detection Dataset

## Dataset Overview

The dataset is used to train the custom YOLOv8 model for vehicle damage detection in the Night Accident Analyzer project.

## Dataset Statistics

- Total Images: 245
- Total Damage Annotations: 1295
- Empty Annotation Files: 14
- Invalid Annotation Lines: 0

## Damage Classes

| Class | Number of Annotations |
|---|---:|
| Broken_Glass | 321 |
| Cracks | 321 |
| Scratches | 352 |
| Broken_Lights | 301 |

## Annotation Format

The dataset uses YOLO object detection annotation format.

Each annotation contains:
- Class ID
- Normalized bounding box center X
- Normalized bounding box center Y
- Normalized bounding box width
- Normalized bounding box height

## Dataset Configuration

The dataset configuration is defined in data.yaml.

The model was trained using:
- Image Size: 640 × 640
- Batch Size: 8
- Training Epochs: 30
- Model: YOLOv8n

## Dataset Usage

The dataset was used for training and evaluating the custom vehicle damage detection model.

## Note

The original dataset images and annotation files are not included in this repository. Contact the project authors for dataset access.

