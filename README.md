# VisionFit AI 👕 — CV Body Measurement Pipeline

VisionFit AI is a smart body measurement system that estimates 10 body measurements from a single image using **MediaPipe pose landmarks + MobileNetV2 CNN + MLP regression**, then maps measurements to clothing sizes across 5 brand charts.

---

## 🚀 Features

- **Instant Measurements**: Get accurate body measurements from a single photo.
- **Smart Sizing**: Automatic size recommendations across international brand charts.
- **Interactive UI**: Premium Streamlit dashboard for easy analysis.
- **Modular Design**: Clean, package-based structure for easy integration.

## 📂 Project Structure

```text
Body-Measurement-Using-CV/
├── app.py              # Streamlit Web Application
├── src/                # Core Logic Package
│   ├── model.py        # CNN Model Architecture
│   ├── predictor.py    # High-level Prediction API
│   └── utils.py        # Helper functions & Size Charts
├── models/             # Store trained model weights (.pth) and scalers (.pkl)
├── requirements.txt    # Project dependencies
└── README.md
```

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ravikrishnaj25/Body-Measurement-Using-CV.git
   cd Body-Measurement-Using-CV
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure you have the model weights:
   Place `visionfit_model.pth` and `scalers.pkl` in the `models/` directory.

## 💻 Usage

### Launch the Web Dashboard
**React + FastAPI (Production-Ready)**:
1. Start the Backend API:
   ```bash
   python server.py
   ```
2. Start the Frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### Using as a Python Library
```python
from src.predictor import VisionFitPredictor

predictor = VisionFitPredictor(
    model_path="models/visionfit_model.pth", 
    scaler_path="models/scalers.pkl"
)

result = predictor.predict("my_photo.jpg")
print(result["measurements"])
print(result["sizes"])
```

## 📐 Architecture

1. **Input Image**: A single front-facing full-body photo.
2. **Backbone**: MobileNetV2 extracts deep visual features.
3. **Pose Extraction**: MediaPipe BlazePose detects 33 landmarks for geometric ratios.
4. **Fusion & Regression**: Features are concatenated and fed into an MLP head to predict measurements in cm.
5. **Mapping**: Results are mapped to brand-specific size charts.

---

© 2026 VisionFit AI • Advanced Body Measurement System
