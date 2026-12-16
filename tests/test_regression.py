import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app as service
from audio_data import ALL_CLASSES, recordings, split_recordings
from veri_artir import augment_noise


class DataTests(unittest.TestCase):
    def test_disjoint_reproducible_partitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in ALL_CLASSES:
                folder = root / label
                folder.mkdir()
                for i in range(10):
                    (folder / f"{i}.wav").write_bytes(f"{label}-{i}".encode())
                (folder / "0_aug_noise.wav").write_bytes(b"legacy")
                (folder / "copy.wav").write_bytes(f"{label}-0".encode())
                (folder / "original.ogg").write_bytes(f"{label}-ogg".encode())
            rows = recordings(root)
            self.assertEqual(len(rows), 99)
            partitions = split_recordings(rows)
            self.assertEqual(partitions, split_recordings(rows))
            sets = [set(path for path, _ in part) for part in partitions]
            self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
            for part in partitions:
                self.assertEqual(set(label for _, label in part), set(ALL_CLASSES))

    def test_insufficient_data(self):
        with self.assertRaises(ValueError):
            split_recordings([])

    def test_augmentation_shape_range_and_determinism(self):
        data = np.linspace(-1, 1, 100, dtype=np.float32)
        first = augment_noise(data, np.random.default_rng(42))
        second = augment_noise(data, np.random.default_rng(42))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, data.shape)
            self.assertTrue(np.all(np.abs(a) <= 1))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = service.app.test_client()
        self.labels = sorted(ALL_CLASSES)
        scores = np.zeros((1, len(self.labels)))
        scores[0, self.labels.index("hungry")] = 0.8
        scores[0, self.labels.index("noise")] = 0.2
        self.result = service.summarize_predictions([[0.9]], scores, self.labels)

    def upload(self, filename="audio.wav"):
        return self.client.post("/analyze", data={"file": (io.BytesIO(b"audio"), filename)})

    def test_interface_and_health(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertIn(b'name="file"', self.client.get("/").data)
        self.assertEqual(self.client.get("/health").json, {"status": "ok"})

    def test_predictions(self):
        self.assertEqual(self.result["top_reason"], "hungry")
        self.assertTrue(self.result["is_crying"])
        scores = np.zeros((1, len(self.labels)))
        scores[0, self.labels.index("hungry")] = 1
        self.assertIsNone(service.summarize_predictions([[0.2]], scores, self.labels)["top_reason"])

    def test_success_and_cleanup(self):
        paths = []
        def analyze(path):
            self.assertTrue(path.is_file())
            paths.append(path)
            return self.result
        with patch.object(service, "ses_analiz_et", side_effect=analyze):
            response = self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, self.result)
        self.assertFalse(paths[0].exists())

    def test_invalid_requests(self):
        self.assertEqual(self.client.post("/analyze").status_code, 400)
        self.assertEqual(self.upload("file.exe").status_code, 400)
        with patch.object(service, "ses_analiz_et", side_effect=service.InvalidAudio("Invalid")):
            self.assertEqual(self.upload().status_code, 400)

    def test_missing_model(self):
        with patch.object(service, "ses_analiz_et", side_effect=FileNotFoundError("/private/model")):
            response = self.upload()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"/private", response.data)

    def test_internal_error(self):
        with patch.object(service, "ses_analiz_et", side_effect=RuntimeError("private path")):
            response = self.upload()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private path", response.data)

    def test_size_limit(self):
        with patch.dict(service.app.config, {"MAX_CONTENT_LENGTH": 128}):
            response = self.upload()
        self.assertEqual(response.status_code, 413)
        self.assertIn("error", response.json)


if __name__ == "__main__":
    unittest.main()
