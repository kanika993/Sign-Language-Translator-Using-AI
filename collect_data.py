import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ------------------- Configuration -------------------
# Define the signs you want to collect
SIGNS = ['Hello', 'Okay',  'Yes', 'No', 'Sorry']
SAMPLES_PER_SIGN = 700  # more samples = better accuracy
OUT_DIR = "data/raw"     # folder to save samples

# Create output directory if not exists
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------- MediaPipe Setup -------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_xy(hand_landmarks):
    """
    Extract x,y coordinates for 21 landmarks (42 features).
    Returns a numpy array of shape (42,).
    """
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y])
    return np.array(coords, dtype=np.float32)

def collect(label):
    """
    Collect training samples for a given sign label.
    Saves each sample as a .npy file in OUT_DIR.
    """
    cap = cv2.VideoCapture(0)
    time.sleep(2)  # short delay before starting
    count = 0
    print(f"Collecting data for: {label}")

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:
        while count < SAMPLES_PER_SIGN:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                # Extract features
                xy = extract_xy(results.multi_hand_landmarks[0])
                np.save(os.path.join(OUT_DIR, f"{label}_{count}.npy"), xy)
                count += 1

                # Draw landmarks for feedback
                mp_drawing.draw_landmarks(
                    frame,
                    results.multi_hand_landmarks[0],
                    mp_hands.HAND_CONNECTIONS
                )

            # Show progress on screen
            cv2.putText(frame, f"{label}: {count}/{SAMPLES_PER_SIGN}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
            cv2.imshow("Collecting Data", frame)

            # Press 'q' to stop early
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

# ------------------- Main -------------------
if __name__ == "__main__":
    for sign in SIGNS:
        collect(sign)
    print("✅ Data collection complete!")