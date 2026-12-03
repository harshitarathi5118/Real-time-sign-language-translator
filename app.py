
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import pyttsx3
import threading

from collections import deque, Counter
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #26356b;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
.stButton button {
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("models/isl_random_forest.pkl")


model = load_model()


# ---------------- SPEECH ----------------

def speak_text(text):
    def task():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    threading.Thread(target=task, daemon=True).start()


# ---------------- SESSION STATE ----------------

if "sentence" not in st.session_state:
    st.session_state.sentence = ""

if "last_letter" not in st.session_state:
    st.session_state.last_letter = "None"


# ---------------- MEDIAPIPE ----------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


class SignLanguageProcessor(VideoProcessorBase):

    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.history = deque(maxlen=7)
        self.prediction = "None"
        self.confidence = 0.0
        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        features = np.zeros(126, dtype=np.float32)

        if results.multi_hand_landmarks:

            hand_data = []

            for hand_landmarks in results.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                hand_array = []

                for landmark in hand_landmarks.landmark:
                    hand_array.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                hand_data.append(hand_array)

            hand_data.sort(key=lambda x: x[0])

            for i, hand in enumerate(hand_data[:2]):
                features[i * 63:(i + 1) * 63] = hand

            input_data = pd.DataFrame(
                [features],
                columns=model.feature_names_in_
            )

            probabilities = model.predict_proba(input_data)[0]

            index = np.argmax(probabilities)
            confidence = float(probabilities[index])
            prediction = model.classes_[index]

            if confidence >= 0.45:
                self.history.append(prediction)

            if self.history:
                stable = Counter(self.history).most_common(1)[0][0]
            else:
                stable = "Uncertain"

            with self.lock:
                self.prediction = stable
                self.confidence = confidence

        else:
            self.history.clear()

            with self.lock:
                self.prediction = "None"
                self.confidence = 0.0

        with self.lock:
            prediction = self.prediction
            confidence = self.confidence

        cv2.putText(
            image,
            f"Prediction: {prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Confidence: {confidence * 100:.1f}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# ---------------- HEADER ----------------

st.markdown(
    '<div class="title">🤟 Real-Time Sign Language Translator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Convert hand gestures into text and speech using Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- MAIN LAYOUT ----------------

left, right = st.columns([1.5, 1])

with left:

    st.subheader("📷 Live Sign Detection")

    ctx = webrtc_streamer(
        key="sign-language-translator",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=SignLanguageProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    if ctx.video_processor:
        with ctx.video_processor.lock:
            current_letter = ctx.video_processor.prediction
            confidence = ctx.video_processor.confidence

        st.session_state.last_letter = current_letter

        st.metric(
            "Detected Sign",
            current_letter
        )

        st.progress(
            min(max(confidence, 0.0), 1.0),
            text=f"Confidence: {confidence * 100:.1f}%"
        )

with right:

    st.subheader("📝 Sentence Builder")

    st.markdown("**Current prediction:**")

    st.title(st.session_state.last_letter)

    if st.button("➕ Add Predicted Letter", use_container_width=True):

        letter = st.session_state.last_letter

        if letter not in ["None", "Uncertain"]:
            st.session_state.sentence += letter

    if st.button("␣ Add Space", use_container_width=True):
        st.session_state.sentence += " "

    if st.button("⌫ Delete Last Character", use_container_width=True):
        st.session_state.sentence = st.session_state.sentence[:-1]

    if st.button("🗑️ Clear Sentence", use_container_width=True):
        st.session_state.sentence = ""

    st.divider()

    st.markdown("**Your translated text:**")

    st.text_area(
        "Sentence",
        value=st.session_state.sentence,
        height=130,
        disabled=True
    )

    if st.button("🔊 Speak Sentence", use_container_width=True):

        if st.session_state.sentence.strip():
            speak_text(st.session_state.sentence)
            st.success("Speech started!")
        else:
            st.warning("Please add some letters first.")


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>Built with Python • MediaPipe • OpenCV • Scikit-learn • Streamlit</center>",
    unsafe_allow_html=True
)
