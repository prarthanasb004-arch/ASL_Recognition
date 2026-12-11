import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

DATA_PATH = "dynamic_data"
SEQ_LEN = 80


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.5
)


def extract_features(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if not results.multi_hand_landmarks:
        return None

    data_aux = []
    x_, y_ = [], []

    for hand_landmarks in results.multi_hand_landmarks:
        for lm in hand_landmarks.landmark:
            x_.append(lm.x)
            y_.append(lm.y)

        for lm in hand_landmarks.landmark:
            data_aux.append(lm.x - min(x_))
            data_aux.append(lm.y - min(y_))

    return np.array(data_aux)


def resample_sequence(seq, target_len=SEQ_LEN):
    indices = np.linspace(0, len(seq)-1, target_len).astype(int)
    return seq[indices]


def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    sequence = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        features = extract_features(frame)
        if features is not None:
            sequence.append(features)

    cap.release()

    if len(sequence) < 5:
        return None

    sequence = np.array(sequence)
    return resample_sequence(sequence)


actions = [f for f in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, f))]
print("Detected classes:", actions)

class_video_counts = {}

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    videos = [v for v in os.listdir(action_path) if v.endswith(('.mp4', '.avi', '.mov'))]
    class_video_counts[action] = len(videos)

min_samples = min(class_video_counts.values())

print("\nClass distribution (before):")
for k, v in class_video_counts.items():
    print(f"{k}: {v}")

print(f"\nUsing {min_samples} samples per class for balance")

X, y = [], []

for label, action in enumerate(actions):
    action_path = os.path.join(DATA_PATH, action)
    videos = [v for v in os.listdir(action_path) if v.endswith(('.mp4', '.avi', '.mov'))]

    
    videos = videos[:min_samples]

    for video in tqdm(videos, desc=f"Processing {action}"):
        video_path = os.path.join(action_path, video)

        sequence = process_video(video_path)
        if sequence is None:
            continue

        X.append(sequence)
        y.append(label)


# FINAL DATA
X = np.array(X)
y = np.array(y)

print("\nFinal dataset:")
print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================
# SAVE
# =========================
np.save("X.npy", X)
np.save("y.npy", y)
np.save("actions.npy", actions)

print(" dataset ready")








