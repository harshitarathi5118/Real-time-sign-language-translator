
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import pyttsx3
import threading

from collections import deque, Counter

# Load trained model
model = joblib.load("models/isl_random_forest.pkl")

# Speech function
def speak_text(text):
    def speech_task():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    thread = threading.Thread(
        target=speech_task,
        daemon=True
    )
    thread.start()


# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera could not be opened!")
    hands.close()
    raise SystemExit

# Prediction settings
prediction_history = deque(maxlen=7)
confidence_threshold = 0.45

# Sentence storage
sentence = ""
current_prediction = "None"
current_confidence = 0.0

# Prevent overlapping speech
speech_lock = threading.Lock()
speech_running = False


def speak_sentence(text):
    global speech_running

    if speech_running:
        return

    speech_running = True

    def speech_task():
        global speech_running

        try:
            with speech_lock:
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
                engine.stop()
        finally:
            speech_running = False

    threading.Thread(
        target=speech_task,
        daemon=True
    ).start()


print("========== REAL-TIME ISL TRANSLATOR ==========")
print("A - Add predicted letter")
print("SPACE - Add space")
print("BACKSPACE - Delete")
print("C - Clear sentence")
print("S - Speak sentence")
print("ESC - Exit")

try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        hand_data = []

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = []

                for point in hand_landmarks.landmark:
                    landmarks.extend([
                        point.x,
                        point.y,
                        point.z
                    ])

                hand_data.append(landmarks)

            hand_data.sort(key=lambda h: h[0])

            features = []

            for i in range(2):

                if i < len(hand_data):
                    features.extend(hand_data[i])
                else:
                    features.extend([0.0] * 63)

            input_data = pd.DataFrame(
                [features],
                columns=model.feature_names_in_
            )

            probabilities = model.predict_proba(input_data)[0]

            best_index = np.argmax(probabilities)

            confidence = probabilities[best_index]
            prediction = model.classes_[best_index]

            if confidence >= confidence_threshold:
                prediction_history.append(prediction)
            else:
                prediction_history.clear()

            if prediction_history:

                current_prediction = Counter(
                    prediction_history
                ).most_common(1)[0][0]

                current_confidence = confidence

            else:
                current_prediction = "Uncertain"
                current_confidence = confidence

        else:
            prediction_history.clear()
            current_prediction = "None"
            current_confidence = 0.0

        # Display prediction
        cv2.putText(
            frame,
            f"Prediction: {current_prediction}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {current_confidence * 100:.1f}%",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # Display sentence
        cv2.putText(
            frame,
            "Text: " + sentence[-35:],
            (10, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "A:Add | SPACE:Space | BACKSPACE:Delete",
            (10, frame.shape[0] - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "C:Clear | S:Speak | ESC:Exit",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.imshow("Real-Time ISL Translator", frame)

        key = cv2.waitKey(1) & 0xFF

        # Add predicted letter
        if key == ord("a") and current_prediction not in [
            "None", "Uncertain"
        ]:
            sentence += current_prediction

        # Add space
        elif key == 32:
            sentence += " "

        # Delete last character
        elif key in (8, 127):
            sentence = sentence[:-1]

        # Clear sentence
        elif key == ord("c"):
            sentence = ""

        # Speak sentence
        elif key == ord("s"):

            if sentence.strip():
                speak_sentence(sentence)

        # Exit
        elif key == 27:
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()

print("Translator stopped.")
