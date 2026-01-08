import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# Load model & labele
model = load_model("model/bisindo_model.h5")
labels = np.load("model/bisindo_labels.npy", allow_pickle=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Threshold confidence
CONF_THRESHOLD = 0.6

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    left_hand = [0.0]*63
    right_hand = [0.0]*63

    hands_detected = False
    if result.multi_hand_landmarks and result.multi_handedness:
        hands_detected = True
        for hand_lm, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
            hand_label = hand_info.classification[0].label
            coords = []
            for lm in hand_lm.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            if hand_label == "Left":
                left_hand = coords
            elif hand_label == "Right":
                right_hand = coords

    landmarks_all = left_hand + right_hand
    X_input = np.array(landmarks_all).reshape(1, -1)
    # Normalisasi realtime sama seperti training
    X_input = X_input - np.mean(X_input, axis=0)
    X_input = X_input / (np.std(X_input, axis=0) + 1e-6)

    if hands_detected:
        prediction = model.predict(X_input, verbose=0)
        conf = np.max(prediction)
        if conf >= CONF_THRESHOLD:
            pred_label = labels[np.argmax(prediction)]
        else:
            pred_label = "NONE"
    else:
        pred_label = "NONE"
        conf = 0.0

    cv2.putText(frame, f"{pred_label} ({conf:.2f})", (10,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)

    if result.multi_hand_landmarks:
        for hand_lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Realtime BISINDO Prediction", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
