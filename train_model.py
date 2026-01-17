import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

# ------------------- Configuration -------------------
# Labels must match your main.py order
SIGNS = ['Hello', 'Okay', 'Thank You', 'Yes', 'No', 'Sorry']
RAW_DIR = "data/raw"
MODEL_PATH = "sign_model/my_model.h5"
os.makedirs("sign_model", exist_ok=True)

# ------------------- Dataset Loader -------------------
def load_dataset():
    """
    Load dataset from RAW_DIR.
    Each .npy file contains 42 features (x,y for 21 landmarks).
    """
    X, y = [], []
    for f in os.listdir(RAW_DIR):
        if f.endswith(".npy"):
            label = f.split("_")[0]
            if label in SIGNS:
                X.append(np.load(os.path.join(RAW_DIR, f)))
                y.append(SIGNS.index(label))  # fixed class index order
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def normalize(X):
    """
    Per-sample z-score normalization.
    Ensures each sample has mean ~0 and std ~1.
    """
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1, keepdims=True) + 1e-6
    return (X - m) / s

# ------------------- Model Builder -------------------
def build_model(input_dim, n_classes):
    """
    Build a feedforward neural network for sign classification.
    """
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# ------------------- Main -------------------
if __name__ == "__main__":
    # Load dataset
    X, y = load_dataset()
    if len(X) == 0:
        raise RuntimeError("No data found. Run collect_data.py first.")

    # Normalize features
    X = normalize(X)

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Build and train model
    model = build_model(input_dim=X.shape[1], n_classes=len(SIGNS))
    history = model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=32,
        validation_data=(X_val, y_val)
    )

    # Save model
    model.save(MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

    # ------------------- Evaluation -------------------
    y_pred = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred, axis=1)

    print("\nClassification Report:\n",
          classification_report(y_val, y_pred_classes, target_names=SIGNS))
    print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred_classes))