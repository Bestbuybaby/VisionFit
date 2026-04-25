import math
import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def extract_mediapipe_features(bgr_frame: np.ndarray,
                                landmark_cols: list,
                                pose_estimator) -> np.ndarray | None:
    """
    Runs MediaPipe on a BGR frame and returns a 1-D numpy array of landmark
    features aligned to `landmark_cols`.
    Returns None if no pose is detected.
    """
    h, w = bgr_frame.shape[:2]
    rgb  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    res  = pose_estimator.process(rgb)

    if not res.pose_landmarks:
        return None

    lm = res.pose_landmarks.landmark
    L  = mp_pose.PoseLandmark

    def px(enum):
        pt = lm[enum.value]
        return [pt.x * w, pt.y * h]

    ls = px(L.LEFT_SHOULDER);   rs = px(L.RIGHT_SHOULDER)
    lh = px(L.LEFT_HIP);        rh = px(L.RIGHT_HIP)
    lk = px(L.LEFT_KNEE);       rk = px(L.RIGHT_KNEE)
    la = px(L.LEFT_ANKLE);      ra = px(L.RIGHT_ANKLE)
    le = px(L.LEFT_ELBOW);      re = px(L.RIGHT_ELBOW)
    lw_pt = px(L.LEFT_WRIST);   rw_pt = px(L.RIGHT_WRIST)
    nose  = px(L.NOSE)

    shoulder_w = calculate_distance(ls, rs)
    hip_w      = calculate_distance(lh, rh)
    torso_l    = calculate_distance(ls, lh)
    torso_r    = calculate_distance(rs, rh)
    left_leg   = calculate_distance(lh, lk) + calculate_distance(lk, la)
    right_leg  = calculate_distance(rh, rk) + calculate_distance(rk, ra)
    left_arm   = calculate_distance(ls, le) + calculate_distance(le, lw_pt)
    right_arm  = calculate_distance(rs, re) + calculate_distance(re, rw_pt)
    head_to_ls = calculate_distance(nose, ls)
    ls_to_la   = calculate_distance(ls, la)

    ref = shoulder_w if shoulder_w > 0 else 1.0

    feat_map = {
        "shoulder_w_norm":   shoulder_w  / ref,
        "hip_w_norm":        hip_w       / ref,
        "torso_l_norm":      torso_l     / ref,
        "torso_r_norm":      torso_r     / ref,
        "left_leg_norm":     left_leg    / ref,
        "right_leg_norm":    right_leg   / ref,
        "left_arm_norm":     left_arm    / ref,
        "right_arm_norm":    right_arm   / ref,
        "head_to_ls_norm":   head_to_ls  / ref,
        "full_height_norm":  ls_to_la    / ref,
        "waist_shoulder_ratio": hip_w / shoulder_w,
        "arm_torso_ratio":   left_arm  / (torso_l + 1e-6),
        "leg_torso_ratio":   left_leg  / (torso_l + 1e-6),
        "arm_leg_ratio":     left_arm  / (left_leg + 1e-6),
        "torso_asym":        abs(torso_l - torso_r) / ref,
        "leg_asym":          abs(left_leg - right_leg) / ref,
        "arm_asym":          abs(left_arm - right_arm) / ref,
    }

    return np.array([feat_map[c] for c in landmark_cols], dtype=np.float32)

SIZE_CHARTS = {
    "Generic International": {
        "XS": {"chest": (0,  82),  "waist": (0,  66)},
        "S":  {"chest": (82, 90),  "waist": (66, 74)},
        "M":  {"chest": (90, 98),  "waist": (74, 82)},
        "L":  {"chest": (98, 106), "waist": (82, 90)},
        "XL": {"chest": (106, 114),"waist": (90, 98)},
        "XXL":{"chest": (114, 999),"waist": (98, 999)},
    },
    "US Standard": {
        "XS": {"chest": (0,  84)},
        "S":  {"chest": (84, 92)},
        "M":  {"chest": (92, 100)},
        "L":  {"chest": (100,108)},
        "XL": {"chest": (108,116)},
        "XXL":{"chest": (116,999)},
    },
    "EU/DE": {
        "XS": {"chest": (0,  80)},
        "S":  {"chest": (80, 88)},
        "M":  {"chest": (88, 96)},
        "L":  {"chest": (96, 104)},
        "XL": {"chest": (104,112)},
        "XXL":{"chest": (112,999)},
    },
    "UK": {
        "XS": {"chest": (0,  84)},
        "S":  {"chest": (84, 92)},
        "M":  {"chest": (92, 100)},
        "L":  {"chest": (100,108)},
        "XL": {"chest": (108,116)},
        "XXL":{"chest": (116,999)},
    },
    "IN/Asia": {
        "XS": {"chest": (0,  80)},
        "S":  {"chest": (80, 86)},
        "M":  {"chest": (86, 92)},
        "L":  {"chest": (92, 98)},
        "XL": {"chest": (98, 104)},
        "XXL":{"chest": (104,999)},
    },
}

def recommend_size(measurements: dict) -> dict:
    """
    Given a dict of predicted measurements (cm), return size per brand.
    """
    chest_cm = measurements.get("chest_cm", 0)
    waist_cm = measurements.get("waist_cm", 0)
    recommendations = {}

    for brand, chart in SIZE_CHARTS.items():
        matched = "XXL"   # default fallback
        for size, ranges in chart.items():
            lo, hi = ranges["chest"]
            if lo <= chest_cm < hi:
                if "waist" in ranges:
                    wlo, whi = ranges["waist"]
                    if wlo <= waist_cm < whi:
                        matched = size
                        break
                else:
                    matched = size
                    break
        recommendations[brand] = matched

    return recommendations
