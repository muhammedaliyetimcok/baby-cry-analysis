import numpy as np


def gurultu_ekle(data, rng, oran=0.004):
    noise = rng.standard_normal(len(data))
    return np.clip(data + oran * noise * np.max(np.abs(data)), -1, 1).astype(np.float32)


def zamani_kaydir(data, rng, oran=0.1):
    shift = int(len(data) * rng.uniform(-oran, oran))
    return np.roll(data, shift).astype(np.float32)


def augment_noise(data, rng):
    return gurultu_ekle(data, rng), zamani_kaydir(data, rng)


if __name__ == "__main__":
    print("Noise augmentation runs inside ses_isleme.py on training recordings only.")
