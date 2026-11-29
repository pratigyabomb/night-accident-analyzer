from ultralytics import YOLO

# Load pretrained vehicle detection model
vehicle_model = YOLO("yolov8n.pt")

def detect_vehicles(image):
    results = vehicle_model(image)

    detected_vehicles = []

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = vehicle_model.names[class_id]

            vehicle_classes = [
                "car",
                "motorcycle",
                "bus",
                "truck"
            ]

            if class_name in vehicle_classes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                detected_vehicles.append({
                    "class": class_name,
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2)
                })

    return detected_vehicles
