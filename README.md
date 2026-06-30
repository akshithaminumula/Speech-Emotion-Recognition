# 🎤 Speech Emotion Recognition using Deep Learning

## 📌 Project Overview

This project predicts human emotions from speech audio using Deep Learning.

Users can upload a WAV audio file through a Flask web application, and the system predicts the emotion along with the confidence score.

---

## 🚀 Features

- Upload WAV audio files
- Emotion prediction
- Confidence percentage
- Deep Learning model using TensorFlow/Keras
- Feature extraction using Librosa
- User-friendly Flask web interface

---

## 🛠 Technologies Used

- Python
- Flask
- TensorFlow / Keras
- Librosa
- NumPy
- Scikit-learn
- HTML
- CSS

---

## 📂 Project Structure

```
emotion-recognition/
│
├── app.py
├── train_model.py
├── predict.py
├── feature_extraction.py
├── requirements.txt
├── README.md
│
├── templates/
│      index.html
│
├── static/
│      style.css
│
├── uploads/
│
├── dataset/
│
├── emotion_model.keras
├── scaler.pkl
└── label_encoder.pkl
```

---

## 📊 Dataset

This project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

Emotions:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

---

## ⚙ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/emotion-recognition.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open

```
http://127.0.0.1:5000
```

---

## 📷 Screenshots

### Home Page

(Add Screenshot Here)

### Prediction Result

(Add Screenshot Here)

---

## 🔮 Future Enhancements

- Live microphone recording
- Multiple audio format support
- Better Deep Learning model
- Real-time emotion prediction

---

## 👩‍💻 Author

Akshitha Minumula