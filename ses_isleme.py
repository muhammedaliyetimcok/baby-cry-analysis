import json
import os
from pathlib import Path

import numpy as np

from audio_data import ALL_CLASSES, CRY_CLASSES, load_audio, recordings, split_recordings
from veri_artir import augment_noise

DATASET_PATH = os.environ.get("DATASET_PATH", "./dataset")
YAMNET_URL = os.environ.get("YAMNET_URL", "https://tfhub.dev/google/yamnet/1")
SEED = 42


def extract_features(rows, yamnet, encoder, augment=False):
    import tensorflow as tf

    rng = np.random.default_rng(SEED)
    features, reasons, crying = [], [], []
    for path, label in rows:
        audio = load_audio(path)
        variants = (audio, *augment_noise(audio, rng)) if augment and label == "noise" else (audio,)
        for variant in variants:
            _, embeddings, _ = yamnet(tf.convert_to_tensor(variant, dtype=tf.float32))
            if not embeddings.shape[0]:
                raise ValueError(f"No embeddings: {path}")
            vector = tf.reduce_mean(embeddings, axis=0).numpy()
            if vector.shape != (1024,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid embeddings: {path}")
            features.append(vector)
            reasons.append(label)
            crying.append(int(label in CRY_CLASSES))
    return np.asarray(features, dtype=np.float32), {
        "cry_output": np.asarray(crying, dtype=np.int32),
        "reason_output": encoder.transform(reasons),
    }


def build_model(num_classes):
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.models import Model

    inputs = Input(shape=(1024,), name="yamnet_input")
    shared = Dense(256, activation="relu")(inputs)
    shared = Dropout(0.3)(shared)
    shared = Dense(128, activation="relu")(shared)
    shared = Dropout(0.3)(shared)
    cry = Dense(1, activation="sigmoid", name="cry_output")(shared)
    reason = Dense(num_classes, activation="softmax", name="reason_output")(shared)
    model = Model(inputs=inputs, outputs=[cry, reason])
    model.compile(
        optimizer="adam",
        loss={"cry_output": "binary_crossentropy", "reason_output": "sparse_categorical_crossentropy"},
        metrics={"cry_output": "accuracy", "reason_output": "accuracy"},
    )
    return model


def evaluate(model, features, targets, classes):
    from sklearn.metrics import classification_report, confusion_matrix

    cry, reason = model.predict(features, verbose=0)
    predictions = {
        "cry_output": (cry.ravel() > 0.5).astype(int),
        "reason_output": reason.argmax(axis=1),
    }
    names = {"cry_output": ["no_cry", "cry"], "reason_output": list(classes)}
    result = {}
    for key, predicted in predictions.items():
        labels = list(range(len(names[key])))
        result[key] = {
            "classification_report": classification_report(
                targets[key], predicted, labels=labels, target_names=names[key],
                output_dict=True, zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(targets[key], predicted, labels=labels).tolist(),
            "label_order": names[key],
        }
    return result


def main():
    import tensorflow as tf
    import tensorflow_hub as hub
    from sklearn.preprocessing import LabelEncoder

    tf.keras.utils.set_random_seed(SEED)
    train, validation, test = split_recordings(recordings(DATASET_PATH), SEED)
    encoder = LabelEncoder().fit(ALL_CLASSES)
    yamnet = hub.load(YAMNET_URL)
    x_train, y_train = extract_features(train, yamnet, encoder, os.environ.get("AUGMENT_NOISE", "1") == "1")
    x_val, y_val = extract_features(validation, yamnet, encoder)
    x_test, y_test = extract_features(test, yamnet, encoder)
    model = build_model(len(encoder.classes_))
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=30, batch_size=32)
    metrics = evaluate(model, x_test, y_test, encoder.classes_)
    model.save("bebek_uyku_modeli.h5")
    np.save("classes.npy", encoder.classes_)
    root = Path(DATASET_PATH)
    manifest = {
        name: [{"file": str(path.relative_to(root)), "label": label} for path, label in partition]
        for name, partition in (("train", train), ("validation", validation), ("test", test))
    }
    Path("split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    Path("test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
