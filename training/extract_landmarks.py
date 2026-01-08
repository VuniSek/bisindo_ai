import cv2
import os
import csv
import mediapipe as mp

DATASET_DIR = "dataset/raw/Citra BISINDO"
OUTPUT_CSV = "dataset/landmarks/bisindo_landmarks.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.3
)

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

header = []
for i in range(21):
    header.extend([f"left_x{i}", f"left_y{i}"])
for i in range(21):
    header.extend([f"right_x{i}", f"right_y{i}"])
header.append("label")

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

for label in sorted(os.listdir(DATASET_DIR)):
    label_path = os.path.join(DATASET_DIR, label)
    if not os.path.isdir(label_path):
        continue

    for img_name in os.listdir(label_path):
        img_path = os.path.join(label_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        if not result.multi_hand_landmarks:
            continue

        left_hand = None
        right_hand = None

        for i, handedness in enumerate(result.multi_handedness):
            hand_label = handedness.classification[0].label
            if hand_label == "Left":
                left_hand = result.multi_hand_landmarks[i]
            elif hand_label == "Right":
                right_hand = result.multi_hand_landmarks[i]

        row = []

        if left_hand:
            for lm in left_hand.landmark:
                row.extend([lm.x, lm.y])
        else:
            row.extend([0.0] * 42)

        if right_hand:
            for lm in right_hand.landmark:
                row.extend([lm.x, lm.y])
        else:
            row.extend([0.0] * 42)

        row.append(label)

        with open(OUTPUT_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

hands.close()
