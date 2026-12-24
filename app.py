import os
import tempfile
from pathlib import Path
from threading import Lock

import numpy as np
from flask import Flask, request, render_template, jsonify

from audio_data import ALL_CLASSES, CRY_CLASSES, load_audio

MODEL_YOLU = os.environ.get("MODEL_YOLU", "bebek_uyku_modeli.h5")
SINIF_YOLU = os.environ.get("SINIF_YOLU", "classes.npy")
YAMNET_URL = os.environ.get("YAMNET_URL", "https://tfhub.dev/google/yamnet/1")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

model = None
classes = None
yamnet_model = None
model_lock = Lock()


class InvalidAudio(ValueError):
    pass


def modeli_yukle():
    global model, classes, yamnet_model

    with model_lock:
        if model is not None:
            return
        if not Path(MODEL_YOLU).is_file() or not Path(SINIF_YOLU).is_file():
            raise FileNotFoundError("Model files are missing")
        import tensorflow as tf
        import tensorflow_hub as hub

        labels = np.load(SINIF_YOLU, allow_pickle=False)
        if labels.ndim != 1 or len(labels) != len(ALL_CLASSES) or set(labels.tolist()) != set(ALL_CLASSES):
            raise ValueError("Invalid class labels")
        loaded_model = tf.keras.models.load_model(
            MODEL_YOLU, custom_objects={"KerasLayer": hub.KerasLayer}, compile=False
        )
        loaded_yamnet = hub.load(YAMNET_URL)
        classes, yamnet_model, model = labels, loaded_yamnet, loaded_model


def summarize_predictions(cry_pred, reason_pred, labels):
    cry = np.asarray(cry_pred, dtype=float)
    reason = np.asarray(reason_pred, dtype=float)
    if cry.shape != (1, 1) or reason.shape != (1, len(labels)):
        raise ValueError("Unexpected model output shape")
    if not np.isfinite(cry).all() or not np.isfinite(reason).all():
        raise ValueError("Invalid model output")
    if np.any((cry < 0) | (cry > 1)) or np.any((reason < 0) | (reason > 1)):
        raise ValueError("Model scores outside the probability range")
    if not np.isclose(reason.sum(), 1.0, rtol=0, atol=1e-5):
        raise ValueError("Invalid class probability distribution")
    crying_probability = float(cry[0, 0])
    is_crying = crying_probability > 0.5
    probabilities = sorted(
        ({"label": str(label), "probability": float(score)} for label, score in zip(labels, reason[0])),
        key=lambda item: item["probability"], reverse=True,
    )
    top_label = probabilities[0]["label"]
    top_reason = top_label if is_crying and top_label in CRY_CLASSES else None
    return {
        "is_crying": bool(is_crying),
        "crying_probability": crying_probability,
        "top_reason": top_reason,
        "probabilities": probabilities,
    }


def analyze_waveform(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise InvalidAudio("Geçersiz ses verisi.")
    modeli_yukle()
    import tensorflow as tf
    _, embeddings, _ = yamnet_model(tf.convert_to_tensor(audio, dtype=tf.float32))
    if not embeddings.shape[0]:
        raise InvalidAudio("Ses dosyasından özellik çıkarılamadı.")
    vector = tf.reduce_mean(embeddings, axis=0).numpy()
    if vector.shape != (1024,) or not np.isfinite(vector).all():
        raise ValueError("Invalid embeddings")
    cry, reason = model.predict(vector[None, :], verbose=0)
    return summarize_predictions(cry, reason, classes)


def ses_analiz_et(file_path):
    try:
        audio = load_audio(file_path)
    except Exception as exc:
        raise InvalidAudio("Ses dosyası okunamadı veya 120 saniyeyi aşıyor.") from exc
    return analyze_waveform(audio)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Dosya boyutu sınırı 32 MB."}), 413


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("file")
    if file is None:
        return jsonify({"error": "Dosya bulunamadı. 'file' alanı zorunludur."}), 400
    if not file.filename:
        return jsonify({"error": "Dosya seçilmedi."}), 400
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".wav", ".ogg", ".flac", ".mp3", ".m4a", ".aiff", ".aif"}:
        return jsonify({"error": "Desteklenmeyen ses dosyası uzantısı."}), 400
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ("audio" + suffix)
            file.save(path)
            return jsonify(ses_analiz_et(path))
    except InvalidAudio as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError:
        app.logger.exception("Model files unavailable")
        return jsonify({"error": "Model henüz hazır değil."}), 503
    except Exception:
        app.logger.exception("Audio analysis failed")
        return jsonify({"error": "Analiz sırasında bir hata oluştu."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
