import time
import pickle
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import mediapipe as mp

from .model import VisionFitModel
from .utils import extract_mediapipe_features, recommend_size

IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class VisionFitPredictor:
    """
    High-level interface for body measurement prediction.
    """

    def __init__(self,
                 model_path: str = "models/visionfit_model.pth",
                 scaler_path: str = "models/scalers.pkl"):

        # Load scalers + metadata
        with open(scaler_path, 'rb') as f:
            meta = pickle.load(f)
        self.lm_scaler      = meta["lm_scaler"]
        self.target_scaler  = meta["target_scaler"]
        self.target_cols    = meta["target_cols"]
        self.landmark_cols  = meta["landmark_cols"]

        # Load model
        self.model = VisionFitModel(
            n_landmarks=len(self.landmark_cols),
            n_targets=len(self.target_cols)
        ).to(DEVICE)
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.eval()

        # MediaPipe pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            min_detection_confidence=0.5,
        )

        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def predict(self, image_input) -> dict:
        """
        Predict body measurements from an image.
        """
        t0 = time.time()

        # Load image
        if isinstance(image_input, str):
            bgr = cv2.imread(image_input)
            if bgr is None:
                raise FileNotFoundError(f"Cannot open image: {image_input}")
            pil = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            bgr = image_input
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        elif isinstance(image_input, Image.Image):
            pil = image_input.convert("RGB")
            bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        else:
            raise TypeError("image_input must be path, ndarray, or PIL.Image")

        # Extract landmark features
        lm_feats_raw = extract_mediapipe_features(bgr, self.landmark_cols, self.pose)
        pose_detected = lm_feats_raw is not None

        if not pose_detected:
            lm_feats_raw = np.zeros(len(self.landmark_cols), dtype=np.float32)

        lm_scaled = self.lm_scaler.transform(lm_feats_raw.reshape(1, -1))
        lm_tensor = torch.tensor(lm_scaled, dtype=torch.float32).to(DEVICE)

        # CNN forward pass
        img_tensor = self.transform(pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred_scaled = self.model(img_tensor, lm_tensor).cpu().numpy()

        pred_cm = self.target_scaler.inverse_transform(pred_scaled)[0]

        # Package results
        measurements = {col: round(float(val), 1)
                        for col, val in zip(self.target_cols, pred_cm)}

        sizes = recommend_size(measurements)

        return {
            "measurements":  measurements,
            "sizes":         sizes,
            "inference_ms":  round((time.time() - t0) * 1000),
            "pose_detected": pose_detected,
            "annotated_image": bgr if pose_detected else None
        }
