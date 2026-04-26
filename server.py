from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import cv2
import numpy as np
from PIL import Image
import io
import os
from src.predictor import VisionFitPredictor

app = FastAPI(title="VisionFit API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Predictor
predictor = None

@app.on_event("startup")
def load_model():
    global predictor
    try:
        predictor = VisionFitPredictor(
            model_path="models/visionfit_model.pth",
            scaler_path="models/scalers.pkl"
        )
        print("VisionFit Model Loaded Successfully")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.get("/")
def read_root():
    return {"status": "online", "model": "VisionFit-V1"}

@app.post("/predict")
async def predict_body(file: UploadFile = File(...)):
    if not predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        img_array = np.array(image)
        bgr_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Predict
        result = predictor.predict(bgr_img)
        
        # We don't want to send the BGR image back as-is in JSON
        # Clean up the result for API response
        response = {
            "measurements": result["measurements"],
            "sizes": result["sizes"],
            "inference_ms": result["inference_ms"],
            "pose_detected": result["pose_detected"]
        }
        
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
