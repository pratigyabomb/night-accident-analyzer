from google.colab import files
import cv2
import matplotlib.pyplot as plt

# Open file chooser
uploaded = files.upload()

# Get selected image filename
image_path = next(iter(uploaded.keys()))

# Read image
image = cv2.imread(image_path)

if image is None:
    raise ValueError("Image could not be loaded!")

print("Image uploaded successfully:", image_path)

# Run complete accident analysis
(
    original,
    enhanced,
    vehicle_output,
    damage_output,
    vehicles,
    damages
) = analyze_accident(image_path)

# Display results
images = [
    original,
    enhanced,
    vehicle_output,
    damage_output
]

titles = [
    "Original Image",
    "Enhanced Image",
    "Vehicle Detection",
    "Vehicle Damage Detection"
]

plt.figure(figsize=(16, 10))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
