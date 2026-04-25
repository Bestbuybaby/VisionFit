"""
VisionFit - Step 1: Dataset Preparation
========================================
Converts raw images + ground-truth measurement CSVs into
a feature dataset (MediaPipe landmarks → normalized feature vectors).

Expected folder structure:
  data/
    images/          ← .jpg / .png images of people (front-facing, full-body)
    measurements.csv ← columns: filename, shoulder_cm, chest_cm, waist_cm,
                                  hip_cm, torso_cm, left_leg_cm, right_leg_cm,
                                  left_arm_cm, right_arm_cm, height_cm

Outputs:
  data/features.csv  ← extracted landmark features per image
"""

import cv2
import mediapipe as mp
import math
import csv
import os
import numpy as np
from pathlib import Path

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_pose = mp.solutions.pose
pose    = mp_pose.Pose(static_image_mode=True, model_complexity=2,
                       min_detection_confidence=0.5)

# ── Helpers ───────────────────────────────────────────────────────────────────

def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)


def get_landmark_px(landmarks, landmark_enum, w, h):
    lm = landmarks[landmark_enum.value]
    return [lm.x * w, lm.y * h]


def extract_features(image_path: str) -> dict | None:
    """
    Returns a flat dict of ~20 normalised geometric features extracted
    from MediaPipe pose landmarks.
    Returns None if no pose is detected.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        return None

    h, w = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res   = pose.process(rgb)

    if not res.pose_landmarks:
        return None

    lm = res.pose_landmarks.landmark
    L  = mp_pose.PoseLandmark   # shorthand

    def px(enum):
        return get_landmark_px(lm, enum, w, h)

    # Raw pixel measurements
    ls = px(L.LEFT_SHOULDER);   rs = px(L.RIGHT_SHOULDER)
    lh = px(L.LEFT_HIP);        rh = px(L.RIGHT_HIP)
    lk = px(L.LEFT_KNEE);       rk = px(L.RIGHT_KNEE)
    la = px(L.LEFT_ANKLE);      ra = px(L.RIGHT_ANKLE)
    le = px(L.LEFT_ELBOW);      re = px(L.RIGHT_ELBOW)
    lw = px(L.LEFT_WRIST);      rw = px(L.RIGHT_WRIST)
    nose = px(L.NOSE)

    shoulder_w  = dist(ls, rs)
    hip_w       = dist(lh, rh)
    torso_l     = dist(ls, lh)          # left side
    torso_r     = dist(rs, rh)          # right side
    left_leg    = dist(lh, lk) + dist(lk, la)
    right_leg   = dist(rh, rk) + dist(rk, ra)
    left_arm    = dist(ls, le) + dist(le, lw)
    right_arm   = dist(rs, re) + dist(re, rw)
    head_to_ls  = dist(nose, ls)
    ls_to_la    = dist(ls, la)

    # ── Normalisation ────────────────────────────────────────────────────────
    # Use shoulder_width as the reference unit so the model is
    # scale-invariant (works with different camera distances).
    ref = shoulder_w if shoulder_w > 0 else 1.0

    features = {
        # Raw ratios
        "shoulder_w_norm":  shoulder_w  / ref,   # always 1.0 – kept for completeness
        "hip_w_norm":       hip_w       / ref,
        "torso_l_norm":     torso_l     / ref,
        "torso_r_norm":     torso_r     / ref,
        "left_leg_norm":    left_leg    / ref,
        "right_leg_norm":   right_leg   / ref,
        "left_arm_norm":    left_arm    / ref,
        "right_arm_norm":   right_arm   / ref,
        "head_to_ls_norm":  head_to_ls  / ref,
        "full_height_norm": ls_to_la    / ref,

        # Shape ratios (informative for size prediction)
        "waist_shoulder_ratio": hip_w / shoulder_w,      # proxy for build
        "arm_torso_ratio":      left_arm / (torso_l + 1e-6),
        "leg_torso_ratio":      left_leg / (torso_l + 1e-6),
        "arm_leg_ratio":        left_arm / (left_leg + 1e-6),
        "torso_asym":           abs(torso_l - torso_r) / ref,
        "leg_asym":             abs(left_leg - right_leg) / ref,
        "arm_asym":             abs(left_arm - right_arm) / ref,

        # Raw pixel shoulder_width (helps regression scale outputs back to cm)
        "shoulder_w_px":    shoulder_w,
        "image_width_px":   float(w),
        "image_height_px":  float(h),
    }
    return features


def build_dataset(images_dir: str, gt_csv: str, out_csv: str):
    """
    Iterates over images listed in gt_csv, extracts features,
    and saves features + ground-truth measurements to out_csv.
    """
    gt = {}
    with open(gt_csv, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt[row['filename']] = row

    fieldnames_written = False
    rows_ok  = 0
    rows_err = 0

    with open(out_csv, 'w', newline='') as out:
        writer = None

        for filename, gt_row in gt.items():
            img_path = os.path.join(images_dir, filename)
            feats = extract_features(img_path)

            if feats is None:
                print(f"  [SKIP] No pose detected: {filename}")
                rows_err += 1
                continue

            # Merge features + GT measurements
            merged = {**feats, **{k: v for k, v in gt_row.items() if k != 'filename'}}

            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(merged.keys()))
                writer.writeheader()

            writer.writerow(merged)
            rows_ok += 1

    print(f"\nDataset built → {out_csv}")
    print(f"  Successful: {rows_ok}  |  Skipped (no pose): {rows_err}")


if __name__ == "__main__":
    build_dataset(
        images_dir="data/images",
        gt_csv="data/measurements.csv",
        out_csv="data/features.csv",
    )
