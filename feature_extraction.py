import librosa
import numpy as np


def extract_features(file_path):

    try:

        audio, sample_rate = librosa.load(
            file_path,
            sr=22050,
            duration=3,
            offset=0.5
        )

        result = np.array([])

        # -----------------------------
        # MFCC
        # -----------------------------
        mfcc = np.mean(
            librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=40
            ).T,
            axis=0
        )

        result = np.hstack((result, mfcc))

        # -----------------------------
        # Chroma
        # -----------------------------
        stft = np.abs(librosa.stft(audio))

        chroma = np.mean(
            librosa.feature.chroma_stft(
                S=stft,
                sr=sample_rate
            ).T,
            axis=0
        )

        result = np.hstack((result, chroma))

        # -----------------------------
        # Mel Spectrogram
        # -----------------------------
        mel = np.mean(
            librosa.feature.melspectrogram(
                y=audio,
                sr=sample_rate
            ).T,
            axis=0
        )

        result = np.hstack((result, mel))

        # -----------------------------
        # Zero Crossing Rate
        # -----------------------------
        zcr = np.mean(
            librosa.feature.zero_crossing_rate(
                audio
            ).T,
            axis=0
        )

        result = np.hstack((result, zcr))

        # -----------------------------
        # RMS Energy
        # -----------------------------
        rms = np.mean(
            librosa.feature.rms(
                y=audio
            ).T,
            axis=0
        )

        result = np.hstack((result, rms))

        return result

    except Exception as e:

        print("Feature Extraction Error:", e)

        return np.zeros(182)