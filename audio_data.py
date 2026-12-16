import hashlib
import random
from pathlib import Path

CRY_CLASSES = ("hungry", "bellypain", "tired", "cold_hot", "discomfort", "burping")
ALL_CLASSES = CRY_CLASSES + ("silence", "laugh", "noise")
LEGACY_SUFFIXES = ("_aug_noise", "_aug_shift")


def recordings(root):
    root = Path(root)
    seen = {}
    rows = []
    for label in ALL_CLASSES:
        folder = root / label
        if not folder.is_dir():
            raise ValueError(f"Missing class directory: {folder}")
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".wav", ".ogg"):
                continue
            if path.stem.lower().endswith(LEGACY_SUFFIXES):
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Conflicting labels for identical recording: {path}")
                continue
            seen[digest] = label
            rows.append((path, label))
    return rows


def split_recordings(rows, seed=42):
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for label in ALL_CLASSES:
        group = sorted((row for row in rows if row[1] == label), key=lambda row: str(row[0]))
        if len(group) < 3:
            raise ValueError(f"{label}: at least three distinct recordings required")
        rng.shuffle(group)
        n_test = max(1, round(len(group) * 0.15))
        n_val = max(1, round(len(group) * 0.15))
        test.extend(group[:n_test])
        validation.extend(group[n_test:n_test + n_val])
        train.extend(group[n_test + n_val:])
    for partition in (train, validation, test):
        rng.shuffle(partition)
    return train, validation, test


def load_audio(path, max_seconds=120):
    import librosa
    import numpy as np

    audio, _ = librosa.load(path, sr=16000, mono=True, duration=max_seconds + 1)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Empty or invalid audio")
    if audio.size > 16000 * max_seconds:
        raise ValueError(f"Audio exceeds {max_seconds} seconds")
    return audio.astype(np.float32, copy=False)
