# 🤟 Real-Time Sign Language Translator

An AI-powered Sign Language Alphabet Recognition System that converts hand gestures into text and speech using Computer Vision and Machine Learning.

## 📌 Project Overview

The Real-Time Sign Language Translator recognises hand gestures through a webcam and predicts the corresponding English alphabet (A–Z).

It uses MediaPipe to extract hand landmarks and a Random Forest Classifier to recognise gestures. The predicted letters can be combined into text and converted into speech.

## ✨ Features

- Real-time hand detection using a webcam
- Recognition of 26 alphabet classes (A–Z)
- Hand landmark extraction using MediaPipe
- Machine learning-based gesture classification
- Real-time prediction confidence display
- Sentence building using predicted letters
- Text-to-speech conversion
- Interactive Streamlit dashboard

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image and video processing |
| MediaPipe | Hand landmark detection |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Scikit-learn | Machine learning |
| Random Forest | Alphabet classification |
| Joblib | Model saving and loading |
| Streamlit | Web dashboard |
| Streamlit-WebRTC | Browser webcam integration |
| Pyttsx3 | Text-to-speech conversion |

## 🧠 Model Details

- Algorithm: Random Forest Classifier
- Number of decision trees: 200
- Alphabet classes: 26
- Dataset samples: 2,533
- Training samples: 2,026
- Testing samples: 507
- Test accuracy: 97.44%

The dataset contains 126 hand landmark features and one alphabet label.

## ⚙️ Project Architecture

1. Webcam captures the hand gesture.
2. OpenCV processes the video frames.
3. MediaPipe detects hand landmarks.
4. Landmark coordinates are converted into numerical features.
5. The Random Forest model predicts the alphabet.
6. Predictions are displayed on the Streamlit dashboard.
7. Predicted letters are combined into text.
8. Pyttsx3 converts the text into speech.

## 📁 Project Structure

```text
Real_Time_Sign_Language_Translator/
│
├── dataset/
│   └── sign_landmarks.csv
│
├── models/
│   └── isl_random_forest.pkl
│
├── src/
│   ├── collect_data.py
│   ├── check_dataset.py
│   ├── train_model.py
│   ├── live_predict.py
│   ├── hand_detection.py
│   └── predict.py
│
├── screenshots/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/harshitarathi5118/Real-time-sign-language-translator.git
```

### 2. Open the project folder

```bash
cd Real-time-sign-language-translator
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

Allow webcam access when your browser asks for permission.

## 📊 Results

The trained Random Forest model achieved 97.44% accuracy on the held-out test dataset.

The system supports real-time alphabet prediction, text construction, and speech output.

## ⚠️ Limitations

- Currently focuses on isolated alphabet gestures (A–Z).
- Does not yet perform continuous natural sign language sentence translation.
- Dynamic gestures such as J and Z may require temporal recognition.
- Performance can vary with lighting, camera quality, and hand positioning.
- The reported accuracy is from a held-out dataset split; independent real-world testing is still required.

## 🔮 Future Improvements

- Continuous sign language recognition
- Dynamic gesture recognition
- Word and sentence-level translation
- Improved dataset diversity
- Support for additional sign languages
- Better prediction stability in real-world conditions



## 📸 Project Screenshots

### Dashboard
<img width="1362" height="746" alt="image" src="https://github.com/user-attachments/assets/f749818f-5276-4ce1-badc-78921b0c35f7" />

## 👩‍💻 Author

**Harshita Rathi**
B.Tech Computer Science Engineering — AI & Deep Learning

## 📜 License

This project is developed for educational and academic purposes.
