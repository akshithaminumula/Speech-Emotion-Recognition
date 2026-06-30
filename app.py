from flask import Flask, render_template, request, jsonify
from predict import predict_emotion
import os
import traceback

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

# Create uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "audio" not in request.files:
            return jsonify({
                "error": "No audio file uploaded."
            }), 400

        audio = request.files["audio"]

        if audio.filename == "":
            return jsonify({
                "error": "Please select a WAV file."
            }), 400

        if not audio.filename.lower().endswith(".wav"):
            return jsonify({
                "error": "Only WAV files are supported."
            }), 400

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            audio.filename
        )

        audio.save(filepath)

        print(f"\nAudio Saved: {filepath}")

        emotion, confidence = predict_emotion(filepath)

        return jsonify({
            "emotion": emotion,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:

        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        debug=True
    )