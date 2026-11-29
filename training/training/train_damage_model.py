
import os
import shutil
import yaml
from pathlib import Path
from collections import Counter

from ultralytics import YOLO


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

SOURCE_IMAGES = "/content/SYNDCAR/images"
SOURCE_LABELS = "/content/SYNDCAR/labels_damage"

OUTPUT_DIR = "/content/SYNDCAR_SPLIT"

PROJECT_PATH = (
    "/content/drive/MyDrive/"
    "Night_Accident_Analyzer/Training"
)

RUN_NAME = "damage_detection_group_split_v1"

DATA_YAML = os.path.join(OUTPUT_DIR, "data.yaml")

CLASS_NAMES = [
    "Broken_Glass",
    "Cracks",
    "Scratches",
    "Broken_Lights"
]

GROUPS = {
    "train": ["ID1", "ID5"],
    "val": ["ID2"],
    "test": ["ID3", "ID4"]
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


# ==========================================
# 2. DATASET VALIDATION
# ==========================================

if not os.path.isdir(SOURCE_IMAGES):
    raise FileNotFoundError(SOURCE_IMAGES)

if not os.path.isdir(SOURCE_LABELS):
    raise FileNotFoundError(SOURCE_LABELS)

print("Dataset source folders verified.")


# ==========================================
# 3. CREATE GROUP-BASED DATASET SPLIT
# ==========================================

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

summary = {}

for split, prefixes in GROUPS.items():

    image_out = os.path.join(
        OUTPUT_DIR, split, "images"
    )

    label_out = os.path.join(
        OUTPUT_DIR, split, "labels"
    )

    os.makedirs(image_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)

    image_count = 0
    annotation_counts = Counter()
    empty_labels = 0

    for filename in sorted(os.listdir(SOURCE_IMAGES)):

        if not filename.lower().endswith(IMAGE_EXTENSIONS):
            continue

        if not any(
            filename.startswith(prefix + "_")
            for prefix in prefixes
        ):
            continue

        image_path = os.path.join(
            SOURCE_IMAGES, filename
        )

        label_name = os.path.splitext(filename)[0] + ".txt"

        label_path = os.path.join(
            SOURCE_LABELS, label_name
        )

        if not os.path.exists(label_path):
            print("Missing label:", filename)
            continue

        shutil.copy2(image_path, image_out)
        shutil.copy2(label_path, label_out)

        image_count += 1

        with open(label_path, "r") as f:
            lines = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if not lines:
            empty_labels += 1

        for line in lines:
            class_id = int(line.split()[0])

            if class_id not in range(len(CLASS_NAMES)):
                raise ValueError(
                    f"Invalid class ID {class_id} in {label_name}"
                )

            annotation_counts[class_id] += 1

    summary[split] = {
        "images": image_count,
        "empty_labels": empty_labels,
        "annotations": annotation_counts
    }


# ==========================================
# 4. VERIFY DATASET SPLIT
# ==========================================

print("\nDATASET SPLIT VERIFICATION")
print("=" * 45)

for split, details in summary.items():

    image_count = details["images"]

    label_dir = os.path.join(
        OUTPUT_DIR, split, "labels"
    )

    label_count = len([
        f for f in os.listdir(label_dir)
        if f.endswith(".txt")
    ])

    print(f"\n{split.upper()}")
    print("Images:", image_count)
    print("Labels:", label_count)
    print("Empty labels:", details["empty_labels"])

    if image_count != label_count:
        raise RuntimeError(
            f"Image-label count mismatch in {split}"
        )

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name}: "
            f"{details['annotations'][class_id]}"
        )

total_images = sum(
    details["images"]
    for details in summary.values()
)

print("\nTotal images:", total_images)

if total_images != 245:
    raise RuntimeError(
        f"Expected 245 images, found {total_images}"
    )


# ==========================================
# 5. GENERATE DATASET YAML
# ==========================================

data_config = {
    "path": OUTPUT_DIR,
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": 4,
    "names": {
        i: name
        for i, name in enumerate(CLASS_NAMES)
    }
}

with open(DATA_YAML, "w") as f:
    yaml.safe_dump(
        data_config,
        f,
        sort_keys=False
    )

print("\nFinal data.yaml created:")
print(Path(DATA_YAML).read_text())


# ==========================================
# 6. LOAD PRETRAINED YOLOv8n
# ==========================================

model = YOLO("yolov8n.pt")

print("\nYOLOv8n model loaded successfully.")


# ==========================================
# 7. TRAIN DAMAGE DETECTION MODEL
# ==========================================

print("\nStarting Model 2 training...")

training_results = model.train(

    data=DATA_YAML,

    epochs=100,
    imgsz=640,
    batch=8,

    device=0,
    workers=2,

    pretrained=True,
    optimizer="auto",

    patience=20,
    seed=42,
    deterministic=True,

    project=PROJECT_PATH,
    name=RUN_NAME,

    save=True,
    save_period=10,
    plots=True,
    val=True,

    close_mosaic=10,

    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.3,

    degrees=5.0,
    translate=0.1,
    scale=0.3,

    fliplr=0.5,
    flipud=0.0,

    mosaic=0.5,
    mixup=0.0,

    verbose=True
)

print("\nTRAINING COMPLETED!")


# ==========================================
# 8. LOAD BEST TRAINED CHECKPOINT
# ==========================================

BEST_MODEL_PATH = os.path.join(
    PROJECT_PATH,
    RUN_NAME,
    "weights",
    "best.pt"
)

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError(BEST_MODEL_PATH)

test_model = YOLO(BEST_MODEL_PATH)

print("\nBest Model 2 checkpoint loaded:")
print(BEST_MODEL_PATH)


# ==========================================
# 9. VALIDATION EVALUATION
# ==========================================

print("\nStarting validation evaluation...")

validation_results = test_model.val(
    data=DATA_YAML,
    split="val",
    imgsz=640,
    batch=8,
    device=0,
    plots=True
)

print("\nVALIDATION RESULTS")
print("-" * 40)

print("Precision:", round(validation_results.box.mp, 4))
print("Recall:", round(validation_results.box.mr, 4))
print("mAP50:", round(validation_results.box.map50, 4))
print("mAP50-95:", round(validation_results.box.map, 4))


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

test_images = os.path.join(
    OUTPUT_DIR, "test", "images"
)

image_files = [
    f for f in os.listdir(test_images)
    if f.lower().endswith(IMAGE_EXTENSIONS)
]

print("\nTest images:", len(image_files))
print("\nStarting final test evaluation...")

test_results = test_model.val(
    data=DATA_YAML,
    split="test",
    imgsz=640,
    batch=8,
    device=0,
    plots=True,
    project=PROJECT_PATH,
    name="final_test_evaluation",
    exist_ok=True
)

print("\n========== FINAL TEST RESULTS ==========")

print("Precision:", round(test_results.box.mp, 4))
print("Recall:", round(test_results.box.mr, 4))
print("mAP50:", round(test_results.box.map50, 4))
print("mAP50-95:", round(test_results.box.map, 4))

print("\nPER-CLASS RESULTS")

for i, name in enumerate(test_model.names.values()):

    print(
        name,
        "| Precision:", round(test_results.box.p[i], 4),
        "| Recall:", round(test_results.box.r[i], 4),
        "| mAP50:", round(test_results.box.ap50[i], 4)
    )


# ==========================================
# 11. FINAL OUTPUT
# ==========================================

print("\n========================================")
print("MODEL 2 TRAINING AND EVALUATION COMPLETE")
print("========================================")

print("Final checkpoint:", BEST_MODEL_PATH)
print("Dataset configuration:", DATA_YAML)
