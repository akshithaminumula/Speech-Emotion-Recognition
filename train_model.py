import os
import numpy as np
import pickle

from feature_extraction import extract_features

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# -----------------------------
# Dataset Path
# -----------------------------
DATASET_PATH = "dataset"

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

X = []
y = []

print("Loading Dataset...")

for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.endswith(".wav"):

            try:

                emotion_code = file.split("-")[2]

                if emotion_code not in emotion_map:
                    continue

                emotion = emotion_map[emotion_code]

                path = os.path.join(root, file)

                features = extract_features(path)

                X.append(features)
                y.append(emotion)

            except Exception as e:

                print(file, e)

X = np.array(X)
y = np.array(y)

print("Total Samples :", len(X))
print("Feature Shape :", X.shape)

# -----------------------------
# Normalize Features
# -----------------------------

scaler = StandardScaler()

X = scaler.fit_transform(X)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# -----------------------------
# Encode Labels
# -----------------------------

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

y_cat = to_categorical(y_encoded)

print("Classes :", encoder.classes_)

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# -----------------------------
# Deep Neural Network
# -----------------------------

model = Sequential()

model.add(Dense(512, activation="relu", input_shape=(182,)))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(256, activation="relu"))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(128, activation="relu"))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(64, activation="relu"))

model.add(Dense(8, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------

early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=15,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor="val_accuracy",
    save_best_only=True
)

# -----------------------------
# Train
# -----------------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, checkpoint]
)

# -----------------------------
# Evaluate
# -----------------------------

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nFinal Accuracy :", accuracy)

# -----------------------------
# Save Model
# -----------------------------

model.save("emotion_model.keras")

print("\nTraining Completed Successfully!")