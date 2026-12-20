import base64
import io
import json
import os
import threading
import time
import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HEALTHY_DIR = DATA_DIR / "healthy"
INFECTED_DIR = DATA_DIR / "infected"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
TRAINING_STATIC_DIR = STATIC_DIR / "training"

MODEL_PATH = MODELS_DIR / "maize_binary.keras"
METADATA_PATH = MODELS_DIR / "metadata.json"
HISTORY_PATH = MODELS_DIR / "training_history.json"

IMAGE_SIZE = (128, 128)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_THRESHOLD = 0.70

for folder in [HEALTHY_DIR, INFECTED_DIR, MODELS_DIR, TRAINING_STATIC_DIR, STATIC_DIR / "predictions"]:
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "maize-leaf-research-project"
# Large local uploads are allowed. For very large Kaggle datasets, copying files
# directly into data/healthy and data/infected is faster than browser upload.
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

TRAINING_LOCK = threading.Lock()
STATUS_LOCK = threading.Lock()
TRAINING_STATUS = {
    "running": False,
    "stage": "Idle",
    "message": "Upload images, then start training.",
    "epoch": 0,
    "epochs": 0,
    "percent": 0,
    "metrics": {},
    "error": None,
}

MODEL_CACHE = None
MODEL_CACHE_MTIME = None


def update_status(**kwargs):
    with STATUS_LOCK:
        TRAINING_STATUS.update(kwargs)


def get_status():
    with STATUS_LOCK:
        return dict(TRAINING_STATUS)


def count_images(folder: Path) -> int:
    return sum(
        1
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def dataset_counts():
    return {
        "healthy": count_images(HEALTHY_DIR),
        "infected": count_images(INFECTED_DIR),
    }


def model_info():
    if not METADATA_PATH.exists():
        return None
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_uploaded_images(files, target_dir: Path):
    saved = 0
    rejected = 0

    for file in files:
        if not file or not file.filename:
            continue

        try:
            image = Image.open(file.stream).convert("RGB")
            # Re-save all uploads as JPEG so the TensorFlow training loader gets
            # one predictable image format.
            safe_stem = Path(secure_filename(file.filename)).stem[:60] or "image"
            filename = f"{safe_stem}_{uuid.uuid4().hex[:10]}.jpg"
            image.save(target_dir / filename, format="JPEG", quality=95)
            saved += 1
        except (UnidentifiedImageError, OSError, ValueError):
            rejected += 1

    return saved, rejected


def collect_dataset_files():
    paths = []
    labels = []

    for p in sorted(HEALTHY_DIR.glob("*.jpg")):
        paths.append(str(p))
        labels.append(0)

    for p in sorted(INFECTED_DIR.glob("*.jpg")):
        paths.append(str(p))
        labels.append(1)

    return np.array(paths), np.array(labels, dtype=np.int32)


def decode_training_image(path, label):
    content = tf.io.read_file(path)
    image = tf.io.decode_jpeg(content, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, tf.cast(label, tf.float32)


def make_dataset(paths, labels, batch_size, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(max(len(paths), 1), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(decode_training_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model():
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(*IMAGE_SIZE, 3)),
            augmentation,

            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(192, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling2D(),

            tf.keras.layers.Dense(96, activation="relu"),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


class TrainingProgress(tf.keras.callbacks.Callback):
    def __init__(self, total_epochs):
        super().__init__()
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = epoch + 1
        update_status(
            stage="Training CNN",
            epoch=current,
            epochs=self.total_epochs,
            percent=int((current / self.total_epochs) * 85),
            message=f"Training epoch {current} of {self.total_epochs}",
            metrics={
                "train_accuracy": round(float(logs.get("accuracy", 0)) * 100, 2),
                "val_accuracy": round(float(logs.get("val_accuracy", 0)) * 100, 2),
                "train_loss": round(float(logs.get("loss", 0)), 4),
                "val_loss": round(float(logs.get("val_loss", 0)), 4),
            },
        )


def save_training_plots(history, y_true, y_prob):
    # Training curves
    curve_path = TRAINING_STATIC_DIR / "training_curves.png"
    plt.figure(figsize=(8, 5))
    plt.plot(history.history.get("accuracy", []), label="Training accuracy")
    plt.plot(history.history.get("val_accuracy", []), label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Training Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(curve_path, dpi=150)
    plt.close()

    # Confusion matrix using the normal 0.5 class decision boundary.
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_path = TRAINING_STATIC_DIR / "confusion_matrix.png"

    plt.figure(figsize=(5, 4))
    plt.imshow(cm)
    plt.title("Test Confusion Matrix")
    plt.xticks([0, 1], ["Healthy", "Infected"])
    plt.yticks([0, 1], ["Healthy", "Infected"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()


def train_worker(epochs, batch_size, confidence_threshold):
    global MODEL_CACHE, MODEL_CACHE_MTIME

    try:
        with TRAINING_LOCK:
            update_status(
                running=True,
                stage="Preparing dataset",
                message="Checking images and creating the 80/10/10 split...",
                epoch=0,
                epochs=epochs,
                percent=5,
                metrics={},
                error=None,
            )

            paths, labels = collect_dataset_files()
            counts = dataset_counts()

            if counts["healthy"] < 10 or counts["infected"] < 10:
                raise ValueError(
                    "Please provide at least 10 Healthy and 10 Infected images. "
                    "For a useful research model, use many more images from your Kaggle dataset."
                )

            # 80% train, 20% temporary, then temporary => 10% validation + 10% test.
            train_paths, temp_paths, train_labels, temp_labels = train_test_split(
                paths,
                labels,
                test_size=0.20,
                random_state=42,
                stratify=labels,
            )
            val_paths, test_paths, val_labels, test_labels = train_test_split(
                temp_paths,
                temp_labels,
                test_size=0.50,
                random_state=42,
                stratify=temp_labels,
            )

            train_ds = make_dataset(train_paths, train_labels, batch_size, training=True)
            val_ds = make_dataset(val_paths, val_labels, batch_size)
            test_ds = make_dataset(test_paths, test_labels, batch_size)

            classes = np.unique(train_labels)
            weights = compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=train_labels,
            )
            class_weight = {int(cls): float(w) for cls, w in zip(classes, weights)}

            tf.keras.backend.clear_session()
            model = build_model()

            callbacks = [
                TrainingProgress(epochs),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=4,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=2,
                    min_lr=1e-6,
                ),
            ]

            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=callbacks,
                class_weight=class_weight,
                verbose=0,
            )

            update_status(
                stage="Evaluating model",
                percent=90,
                message="Testing the trained model on unseen images...",
            )

            evaluation = model.evaluate(test_ds, verbose=0, return_dict=True)

            y_prob = np.asarray(model.predict(test_ds, verbose=0)).reshape(-1)
            y_true = np.concatenate([y.numpy().reshape(-1) for _, y in test_ds]).astype(int)
            y_pred = (y_prob >= 0.5).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            model.save(MODEL_PATH)

            metadata = {
                "classes": {"0": "Healthy", "1": "Infected"},
                "image_size": list(IMAGE_SIZE),
                "confidence_threshold": confidence_threshold,
                "decision_boundary": 0.5,
                "dataset": {
                    "healthy_images": counts["healthy"],
                    "infected_images": counts["infected"],
                    "training_images": int(len(train_paths)),
                    "validation_images": int(len(val_paths)),
                    "testing_images": int(len(test_paths)),
                },
                "test_metrics": {
                    "accuracy": round(float(evaluation.get("accuracy", 0)) * 100, 2),
                    "precision": round(float(evaluation.get("precision", 0)) * 100, 2),
                    "recall": round(float(evaluation.get("recall", 0)) * 100, 2),
                    "f1_score": round(float(f1) * 100, 2),
                    "loss": round(float(evaluation.get("loss", 0)), 4),
                },
                "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            HISTORY_PATH.write_text(
                json.dumps(
                    {k: [float(v) for v in values] for k, values in history.history.items()},
                    indent=2,
                ),
                encoding="utf-8",
            )

            save_training_plots(history, y_true, y_prob)

            MODEL_CACHE = model
            MODEL_CACHE_MTIME = MODEL_PATH.stat().st_mtime

            update_status(
                running=False,
                stage="Completed",
                percent=100,
                message="Training completed. The model is ready on the Predict page.",
                metrics=metadata["test_metrics"],
                error=None,
            )

    except Exception as exc:
        update_status(
            running=False,
            stage="Training failed",
            message="The model could not be trained.",
            percent=0,
            error=str(exc),
        )


def load_model():
    global MODEL_CACHE, MODEL_CACHE_MTIME

    if not MODEL_PATH.exists():
        return None

    mtime = MODEL_PATH.stat().st_mtime
    if MODEL_CACHE is None or MODEL_CACHE_MTIME != mtime:
        MODEL_CACHE = tf.keras.models.load_model(MODEL_PATH)
        MODEL_CACHE_MTIME = mtime

    return MODEL_CACHE


def prepare_prediction_image(file_storage):
    image = Image.open(file_storage.stream).convert("RGB")
    preview = image.copy()
    image = image.resize(IMAGE_SIZE)

    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    buffer = io.BytesIO()
    preview.thumbnail((900, 900))
    preview.save(buffer, format="JPEG", quality=90)
    preview_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return arr, preview_b64


@app.route("/")
def home():
    return redirect(url_for("train_page"))


@app.route("/train")
def train_page():
    counts = dataset_counts()
    info = model_info()
    status = get_status()
    return render_template(
        "train.html",
        counts=counts,
        model_info=info,
        status=status,
    )


@app.route("/upload-dataset", methods=["POST"])
def upload_dataset():
    healthy_files = request.files.getlist("healthy_images")
    infected_files = request.files.getlist("infected_images")

    h_saved, h_rejected = save_uploaded_images(healthy_files, HEALTHY_DIR)
    i_saved, i_rejected = save_uploaded_images(infected_files, INFECTED_DIR)

    total_saved = h_saved + i_saved
    total_rejected = h_rejected + i_rejected

    if total_saved:
        flash(
            f"Saved {h_saved} Healthy and {i_saved} Infected images.",
            "success",
        )
    if total_rejected:
        flash(
            f"{total_rejected} file(s) were skipped because they were not valid images.",
            "warning",
        )
    if not total_saved and not total_rejected:
        flash("No images were selected.", "warning")

    return redirect(url_for("train_page"))


@app.route("/clear-dataset", methods=["POST"])
def clear_dataset():
    if get_status()["running"]:
        flash("Cannot clear the dataset while training is running.", "danger")
        return redirect(url_for("train_page"))

    for folder in [HEALTHY_DIR, INFECTED_DIR]:
        for p in folder.glob("*"):
            if p.is_file():
                p.unlink()

    flash("Dataset images were cleared. The trained model was not deleted.", "success")
    return redirect(url_for("train_page"))


@app.route("/start-training", methods=["POST"])
def start_training():
    if get_status()["running"]:
        return jsonify({"ok": False, "message": "Training is already running."}), 409

    try:
        epochs = int(request.form.get("epochs", 12))
        batch_size = int(request.form.get("batch_size", 32))
        threshold_percent = float(request.form.get("confidence_threshold", 70))

        epochs = max(1, min(epochs, 100))
        batch_size = max(4, min(batch_size, 128))
        confidence_threshold = max(0.50, min(threshold_percent / 100.0, 0.99))
    except ValueError:
        return jsonify({"ok": False, "message": "Invalid training settings."}), 400

    counts = dataset_counts()
    if counts["healthy"] < 10 or counts["infected"] < 10:
        return jsonify(
            {
                "ok": False,
                "message": "Upload at least 10 Healthy and 10 Infected images before training.",
            }
        ), 400

    thread = threading.Thread(
        target=train_worker,
        args=(epochs, batch_size, confidence_threshold),
        daemon=True,
    )
    thread.start()

    return jsonify({"ok": True, "message": "Training started."})


@app.route("/training-status")
def training_status():
    status = get_status()
    status["counts"] = dataset_counts()
    status["model_info"] = model_info()
    return jsonify(status)


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    info = model_info()
    result = None
    preview = None

    if request.method == "POST":
        if not MODEL_PATH.exists():
            flash("Train a model first before using prediction.", "warning")
            return redirect(url_for("train_page"))

        file = request.files.get("leaf_image")
        if not file or not file.filename:
            flash("Please choose a maize leaf image.", "warning")
            return render_template("predict.html", model_info=info, result=None, preview=None)

        try:
            arr, preview = prepare_prediction_image(file)
            model = load_model()
            if model is None:
                raise RuntimeError("Saved model could not be loaded.")

            infected_probability = float(model(arr, training=False).numpy().reshape(-1)[0])
            healthy_probability = 1.0 - infected_probability

            predicted_class = "Infected" if infected_probability >= 0.5 else "Healthy"
            confidence = max(infected_probability, healthy_probability)
            threshold = float((info or {}).get("confidence_threshold", DEFAULT_THRESHOLD))

            if confidence < threshold:
                display_label = "Uncertain"
                message = (
                    "The model is not confident enough. Please upload a clearer maize leaf "
                    "image or seek further inspection."
                )
                result_class = "uncertain"
            else:
                display_label = predicted_class
                message = (
                    "The leaf is predicted as Healthy."
                    if predicted_class == "Healthy"
                    else "The leaf is predicted as Infected."
                )
                result_class = predicted_class.lower()

            result = {
                "label": display_label,
                "predicted_class": predicted_class,
                "confidence": round(confidence * 100, 2),
                "threshold": round(threshold * 100, 1),
                "healthy_probability": round(healthy_probability * 100, 2),
                "infected_probability": round(infected_probability * 100, 2),
                "message": message,
                "result_class": result_class,
            }

        except (UnidentifiedImageError, OSError, ValueError) as exc:
            flash(f"Could not read this image: {exc}", "danger")
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "danger")

    return render_template(
        "predict.html",
        model_info=info,
        result=result,
        preview=preview,
    )


@app.errorhandler(413)
def too_large(_error):
    return (
        "The upload is too large for one browser request. Upload the dataset in smaller "
        "batches, or copy your Kaggle images directly into data/healthy and data/infected.",
        413,
    )


if __name__ == "__main__":
    print("Maize Leaf Disease Detection System")
    print("Open: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=True)
