import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import time

label = input("Masukkan label huruf: ").strip().upper()

output_dir = "dataset"
landmark_dir = os.path.join(output_dir, "landmarks")
image_root_dir = os.path.join(output_dir, "images")
image_label_dir = os.path.join(image_root_dir, label)

os.makedirs(landmark_dir, exist_ok=True)
os.makedirs(image_label_dir, exist_ok=True)

csv_path = os.path.join(landmark_dir, "bisindo_landmarks.csv")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

file_exists = os.path.isfile(csv_path)

with open(csv_path, mode="a", newline="") as f:
    writer = csv.writer(f)

    if not file_exists:
        header = []
        for side in ["left", "right"]:
            for i in range(21):
                header += [
                    f"{side}_x{i}",
                    f"{side}_y{i}",
                    f"{side}_z{i}",
                ]
        header.append("label")
        writer.writerow(header)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        left_hand = [0.0] * 63
        right_hand = [0.0] * 63

        if result.multi_hand_landmarks and result.multi_handedness:
            for hand_lm, hand_info in zip(
                result.multi_hand_landmarks,
                result.multi_handedness
            ):
                hand_label = hand_info.classification[0].label

                coords = []
                for lm in hand_lm.landmark:
                    coords.extend([lm.x, lm.y, lm.z])

                if hand_label == "Left":
                    left_hand = coords
                elif hand_label == "Right":
                    right_hand = coords

        landmarks_all = left_hand + right_hand

        if result.multi_hand_landmarks:
            for hand_lm in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_lm,
                    mp_hands.HAND_CONNECTIONS
                )

        cv2.imshow("Capture Dataset BISINDO", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            writer.writerow(landmarks_all + [label])

            timestamp = int(time.time() * 1000)
            img_name = f"{label}_{timestamp}.jpg"
            cv2.imwrite(os.path.join(image_label_dir, img_name), frame)

            print("Data & foto tersimpan:", img_name)

        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
