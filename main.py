import cv2
import mediapipe as mp
import math
import csv
from datetime import datetime, timedelta

# Initialize mediapipe pose class.
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# Function to calculate distance between two points.
def calculate_distance(point1, point2):
    return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

# Function to calculate average from a list of values.
def calculate_average(values):
    return sum(values) / len(values) if values else 0

# Initialize the webcam or video file.
cap = cv2.VideoCapture("sample.mp4")
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()

# Lists to store measurements.
shoulder_widths = []
hip_widths = []
torso_lengths = []
left_leg_lengths = []
right_leg_lengths = []
left_hand_lengths = []
right_hand_lengths = []

# Start time for the 10 seconds capture window.
start_time = datetime.now()
end_time = start_time + timedelta(seconds=10)

while cap.isOpened() and datetime.now() < end_time:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the BGR image to RGB.
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the image and find pose landmarks.
    results = pose.process(image)

    # Convert the image color back so it can be displayed.
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        # Define some key points (shoulders, hips, knees, ankles, elbows, and wrists).
        left_shoulder = [
            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y,
        ]
        right_shoulder = [
            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y,
        ]
        left_hip = [
            landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y,
        ]
        right_hip = [
            landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
            landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y,
        ]
        left_knee = [
            landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y,
        ]
        right_knee = [
            landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
            landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y,
        ]
        left_ankle = [
            landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y,
        ]
        right_ankle = [
            landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
            landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y,
        ]
        left_elbow = [
            landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y,
        ]
        right_elbow = [
            landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
            landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y,
        ]
        left_wrist = [
            landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y,
        ]
        right_wrist = [
            landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
            landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y,
        ]

        # Convert normalized coordinates to pixel values.
        height, width, _ = image.shape
        left_shoulder = [int(left_shoulder[0] * width), int(left_shoulder[1] * height)]
        right_shoulder = [
            int(right_shoulder[0] * width),
            int(right_shoulder[1] * height),
        ]
        left_hip = [int(left_hip[0] * width), int(left_hip[1] * height)]
        right_hip = [int(right_hip[0] * width), int(right_hip[1] * height)]
        left_knee = [int(left_knee[0] * width), int(left_knee[1] * height)]
        right_knee = [int(right_knee[0] * width), int(right_knee[1] * height)]
        left_ankle = [int(left_ankle[0] * width), int(left_ankle[1] * height)]
        right_ankle = [int(right_ankle[0] * width), int(right_ankle[1] * height)]
        left_elbow = [int(left_elbow[0] * width), int(left_elbow[1] * height)]
        right_elbow = [int(right_elbow[0] * width), int(right_elbow[1] * height)]
        left_wrist = [int(left_wrist[0] * width), int(left_wrist[1] * height)]
        right_wrist = [int(right_wrist[0] * width), int(right_wrist[1] * height)]

        # Calculate distances.
        shoulder_width = calculate_distance(left_shoulder, right_shoulder)
        hip_width = calculate_distance(left_hip, right_hip)
        torso_length = calculate_distance(left_shoulder, left_hip)
        left_leg_length = calculate_distance(left_hip, left_knee) + calculate_distance(left_knee, left_ankle)
        right_leg_length = calculate_distance(right_hip, right_knee) + calculate_distance(right_knee, right_ankle)
        left_hand_length = calculate_distance(left_shoulder, left_elbow) + calculate_distance(left_elbow, left_wrist)
        right_hand_length = calculate_distance(right_shoulder, right_elbow) + calculate_distance(right_elbow, right_wrist)

        # Append the measurements to the lists.
        shoulder_widths.append(shoulder_width)
        hip_widths.append(hip_width)
        torso_lengths.append(torso_length)
        left_leg_lengths.append(left_leg_length)
        right_leg_lengths.append(right_leg_length)
        left_hand_lengths.append(left_hand_length)
        right_hand_lengths.append(right_hand_length)

        # Draw the landmarks.
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

    # Display the resulting frame.
    cv2.imshow("Pose Estimation", image)

    key = cv2.waitKey(5) & 0xFF
    if key == 27:  # Press 'ESC' to exit.
        break

cap.release()
cv2.destroyAllWindows()

# Calculate averages
average_shoulder_widths = calculate_average(shoulder_widths)
average_hip_widths = calculate_average(hip_widths)
average_torso_lengths = calculate_average(torso_lengths)
average_left_leg_lengths = calculate_average(left_leg_lengths)
average_right_leg_lengths = calculate_average(right_leg_lengths)
average_left_hand_lengths = calculate_average(left_hand_lengths)
average_right_hand_lengths = calculate_average(right_hand_lengths)

# Print average values
print("Average Shoulder Widths: {:.2f}".format(average_shoulder_widths))
print("Average Hip Widths: {:.2f}".format(average_hip_widths))
print("Average Torso Lengths: {:.2f}".format(average_torso_lengths))
print("Average Left Leg Lengths: {:.2f}".format(average_left_leg_lengths))
print("Average Right Leg Lengths: {:.2f}".format(average_right_leg_lengths))
print("Average Left Hand Lengths: {:.2f}".format(average_left_hand_lengths))
print("Average Right Hand Lengths: {:.2f}".format(average_right_hand_lengths))

# Save averages to CSV
filename = f"measurements_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
with open(filename, 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    csvwriter.writerow(["Measurement", "Average"])
    csvwriter.writerow(["Shoulder Width", average_shoulder_widths])
    csvwriter.writerow(["Hip Width", average_hip_widths])
    csvwriter.writerow(["Torso Length", average_torso_lengths])
    csvwriter.writerow(["Left Leg Length", average_left_leg_lengths])
    csvwriter.writerow(["Right Leg Length", average_right_leg_lengths])
    csvwriter.writerow(["Left Hand Length", average_left_hand_lengths])
    csvwriter.writerow(["Right Hand Length", average_right_hand_lengths])

print(f"Measurements saved to {filename}")
