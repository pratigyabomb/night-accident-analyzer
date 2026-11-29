from ultralytics import YOLO

# Load our custom trained damage detection model
damage_model = YOLO("best.pt")

def detect_vehicle_damage(image):

    results = damage_model(image)

    detected_damages = []

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = damage_model.names[class_id]

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            detected_damages.append({
                "damage": class_name,
                "confidence": confidence,
                "box": (x1, y1, x2, y2)
            })

    return detected_damages
