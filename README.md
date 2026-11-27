# 🚗 Night Accident Analyzer

### AI-Powered Night Image Enhancement and Vehicle Damage Detection

Night Accident Analyzer is an AI-based application designed to improve the visibility of nighttime accident images and identify vehicles and visible vehicle damage using Computer Vision and Deep Learning.

The system combines image enhancement techniques with YOLO-based object detection to generate visual analysis results and a downloadable PDF report.

## ✨ Features

- **Night Image Enhancement:** Improves image visibility using CLAHE and Gamma Correction.
- **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks using YOLOv8.
- **Vehicle Damage Detection:** Identifies four types of visible damage:
  - Broken Glass
  - Cracks
  - Scratches
  - Broken Lights
- **Confidence Scores:** Displays confidence values for detected objects.
- **PDF Report Generation:** Generates a downloadable report containing detection summaries and processed images.
- **Interactive Interface:** Simple and user-friendly application built using Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and enhancement |
| YOLOv8 | Vehicle and damage detection |
| NumPy | Image array operations |
| Streamlit | Web application interface |
| Pillow | Image handling |
| ReportLab | PDF report generation |

## 🧠 Model Information

The project uses two YOLOv8 models:

1. **Vehicle Detection Model:** Pretrained YOLOv8n model for detecting vehicles.
2. **Vehicle Damage Detection Model:** Custom-trained YOLOv8n model trained on a synthetic vehicle damage dataset.

The custom damage detection model identifies Broken Glass, Cracks, Scratches, and Broken Lights.

## ⚙️ How It Works

1. User uploads a nighttime accident image.
2. The image is enhanced using CLAHE and Gamma Correction.
3. YOLOv8 detects vehicles in the enhanced image.
4. The custom-trained YOLOv8 model identifies visible vehicle damage.
5. Detection results and confidence scores are displayed.
6. A PDF report is generated for download.

## 📂 Project Structure

```text
night-accident-analyzer/
│
├── app.py
├── requirements.txt
├── best.pt
└── README.md
```

## 🚀 Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/pratigyabomb/night-accident-analyzer.git
```

**2. Navigate to the project folder**

```bash
cd night-accident-analyzer
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## 🌐 Deployment

The application is intended to be deployed using Streamlit Community Cloud.

## ⚠️ Limitations

- The damage detection model was trained on a relatively small synthetic dataset.
- Detection performance may vary on real-world nighttime accident images.
- Detected damage does not establish actual accident severity, cause, or liability.
- Results should be treated as preliminary and verified by a human.

## 👩‍💻 Author

**Pratigya Bomb**

B.Tech – Computer Science and Engineering

GitHub: [@pratigyabomb](https://github.com/pratigyabomb)

---

*An AI-powered computer vision project for nighttime image enhancement and vehicle damage detection.*
