import pickle
import numpy as np

from tensorflow.keras.models import load_model
from feature_extraction import extract_features

print("Loading model...")

model = load_model("emotion_model.keras")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

print("Model Loaded Successfully")


def predict_emotion(audio_path):

    print(f"Processing: {audio_path}")

    features = extract_features(audio_path)

    features = scaler.transform([features])

    prediction = model.predict(features, verbose=0)

    predicted_index = np.argmax(prediction)

    emotion = encoder.inverse_transform([predicted_index])[0]

    confidence = float(np.max(prediction))

    print("\nPrediction Probabilities")

    for label, prob in zip(encoder.classes_, prediction[0]):
        print(f"{label:10s} : {prob*100:.2f}%")

    print(f"\nPredicted Emotion : {emotion}")
    print(f"Confidence        : {confidence*100:.2f}%")

    return emotion, confidence