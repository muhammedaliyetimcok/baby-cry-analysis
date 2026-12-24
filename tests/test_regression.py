import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app as service
from audio_data import ALL_CLASSES, load_audio, recordings, split_recordings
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

    def test_decode_wav_and_duration_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(2)
                audio.setsampwidth(2)
                audio.setframerate(8000)
                audio.writeframes(b"\x00\x00\x00\x00" * 10000)
            decoded = load_audio(path)
            self.assertEqual(decoded.shape, (20000,))
            self.assertEqual(decoded.dtype, np.float32)
            self.assertTrue(np.isfinite(decoded).all())
            np.testing.assert_array_equal(decoded, np.zeros(20000, dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                load_audio(path, max_seconds=1)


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

    def test_conflicting_model_outputs_do_not_invent_a_reason(self):
        scores = np.zeros((1, len(self.labels)))
        scores[0, self.labels.index("silence")] = 0.95
        scores[0, self.labels.index("hungry")] = 0.05
        result = service.summarize_predictions([[0.9]], scores, self.labels)
        self.assertTrue(result["is_crying"])
        self.assertIsNone(result["top_reason"])
        self.assertEqual(result["probabilities"][0]["label"], "silence")

    def test_invalid_probability_distributions(self):
        scores = np.zeros((1, len(self.labels)))
        scores[0, 0] = 1
        for score in (-0.1, 1.1, np.nan, np.inf):
            with self.subTest(score=score), self.assertRaises(ValueError):
                service.summarize_predictions([[score]], scores, self.labels)
        invalid_scores = [
            np.full_like(scores, 0.5),
            np.full_like(scores, np.nan),
            np.array([[-0.1, 1.1, *([0] * (len(self.labels) - 2))]]),
        ]
        for invalid in invalid_scores:
            with self.subTest(scores=invalid), self.assertRaises(ValueError):
                service.summarize_predictions([[0.9]], invalid, self.labels)

    def test_actual_decoder_rejects_corrupt_upload(self):
        with patch.object(service, "analyze_waveform") as infer:
            response = self.upload("invalid.wav")
        self.assertEqual(response.status_code, 400)
        infer.assert_not_called()

    def test_invalid_waveform_does_not_attempt_model_load(self):
        with patch.object(service, "modeli_yukle") as load_model:
            for invalid in ([], [[1, 2]], [float("nan")]):
                with self.subTest(audio=invalid), self.assertRaises(service.InvalidAudio):
                    service.analyze_waveform(invalid)
        load_model.assert_not_called()

    def test_valid_upload_decodes_before_inference(self):
        payload = io.BytesIO()
        with wave.open(payload, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x00\x00" * 16000)
        payload.seek(0)
        with patch.object(service, "analyze_waveform", return_value=self.result) as infer:
            response = self.client.post("/analyze", data={"file": (payload, "sample.wav")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, self.result)
        np.testing.assert_array_equal(infer.call_args.args[0], np.zeros(16000, dtype=np.float32))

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


class ModelTests(unittest.TestCase):
    def test_train_save_load_and_analyze_with_stubbed_embeddings(self):
        import tensorflow as tf
        import tensorflow_hub as hub

        from ses_isleme import build_model, evaluate

        tf.keras.utils.set_random_seed(42)
        labels = np.array(sorted(ALL_CLASSES))
        model = build_model(len(labels))
        features = np.zeros((2, 1024), dtype=np.float32)
        targets = {
            "cry_output": np.array([0, 1], dtype=np.int32),
            "reason_output": np.array([labels.tolist().index("silence"), labels.tolist().index("hungry")], dtype=np.int32),
        }
        model.train_on_batch(features, targets)
        metrics = evaluate(model, features, targets, labels)
        self.assertEqual(len(metrics["cry_output"]["confusion_matrix"]), 2)
        self.assertEqual(len(metrics["reason_output"]["confusion_matrix"]), len(labels))

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.h5"
            labels_path = Path(tmp) / "classes.npy"
            model.save(model_path)
            np.save(labels_path, labels)
            def fake_yamnet(_):
                return None, tf.zeros((2, 1024)), None
            payload = io.BytesIO()
            with wave.open(payload, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\x00\x00" * 16000)
            payload.seek(0)
            with patch.multiple(
                service, MODEL_YOLU=str(model_path), SINIF_YOLU=str(labels_path),
                model=None, classes=None, yamnet_model=None,
            ), patch.object(hub, "load", return_value=fake_yamnet):
                response = service.app.test_client().post(
                    "/analyze", data={"file": (payload, "sample.wav")}
                )
            self.assertEqual(response.status_code, 200)
            self.assertEqual({item["label"] for item in response.json["probabilities"]}, set(labels))
            self.assertAlmostEqual(sum(item["probability"] for item in response.json["probabilities"]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
