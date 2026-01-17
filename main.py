import cv2  # handles webcam input
import mediapipe as mp  # Google library for hand tracking
import numpy as np  # numerical operations
import tensorflow as tf  # loads and runs the trained model
from deepface import DeepFace  # facial analysis (optional)
from collections import deque  # stores predictions for smoothing

# ------------------- TensorFlow Model -------------------
model_path = "sign_model/my_model.h5"  # load the trained model
try:
    model = tf.keras.models.load_model(model_path)
    print("TensorFlow model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")

# Sign labels (update as per your model)
sign_labels = ['Hello', 'Okay',  'Yes', 'No', 'Sorry']

# ------------------- MediaPipe Hand Detection -------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils  # draws landmarks on video frame
hands = mp_hands.Hands(
    max_num_hands=1,  # detect only 1 hand
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ------------------- Smooth Predictions -------------------
prediction_history = deque(maxlen=5)  # store last 5 predictions

# ------------------- Webcam Setup -------------------
cap = cv2.VideoCapture(0)  # open default webcam
print("Press 'q' to quit. Press 'd' for DeepFace analysis.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    key = cv2.waitKey(1) & 0xFF  # capture key press

    # ------------------- DeepFace on Webcam -------------------
    if key == ord('d'):
        try:
            result = DeepFace.analyze(frame, actions=['age', 'gender', 'emotion'], enforce_detection=False)
            age = result[0]['age']
            gender = result[0]['gender']
            emotion = result[0]['dominant_emotion']
            print(f"Webcam -> Age: {age}, Gender: {gender}, Emotion: {emotion}")

            # Show results on screen
            cv2.putText(frame, f"Age: {age}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            cv2.putText(frame, f"Gender: {gender}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            cv2.putText(frame, f"Emotion: {emotion}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        except Exception as e:
            print("DeepFace webcam error:", e)

    # ------------------- DeepFace on Photo -------------------
    if key == ord('p'):  # press 'p' to analyze a photo
        try:
            image_path = r"D:\Projects\test.jpg"  # change to your photo path
            photo = cv2.imread(image_path)
            if photo is None:
                print("Error: Photo not found at given path.")
            else:
                result = DeepFace.analyze(photo, actions=['age', 'gender', 'emotion'], enforce_detection=False)
                age = result[0]['age']
                gender = result[0]['gender']
                emotion = result[0]['dominant_emotion']

                print(f"Photo -> Age: {age}, Gender: {gender}, Emotion: {emotion}")

                cv2.putText(photo, f"Age: {age}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                cv2.putText(photo, f"Gender: {gender}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                cv2.putText(photo, f"Emotion: {emotion}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

                cv2.imshow("Photo Analysis", photo)
                cv2.waitKey(0)
                cv2.destroyWindow("Photo Analysis")
        except Exception as e:
            print("DeepFace photo error:", e)

    # ------------------- Quit -------------------
    if key == ord('q'):
        break

    # ------------------- Hand Detection -------------------
    frame = cv2.flip(frame, 1)  # mirror effect
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    predicted_sign_text = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Prepare input for model
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)
            landmarks = np.array(landmarks).reshape(1, -1)

            # Predict sign
            try:
                prediction = model.predict(landmarks)
                predicted_sign = sign_labels[np.argmax(prediction)]
                prediction_history.append(predicted_sign)

                # Smooth prediction
                predicted_sign_text = max(set(prediction_history), key=prediction_history.count)
            except Exception as e:
                predicted_sign_text = "Prediction Error"

    # Display prediction
    if predicted_sign_text:
        cv2.putText(frame, f"Sign: {predicted_sign_text}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Recognition", frame)

cap.release()
cv2.destroyAllWindows()