# Smart Baby Sleep Management

An audio classification project developed for a Management Information Systems graduation project at Bilecik Şeyh Edebali University. It uses YAMNet embeddings and a two-output TensorFlow/Keras model to classify infant audio. A Flask web interface and API accept audio uploads; a separate script supports local microphone testing.

This is a research prototype, not a medical device. The model cannot determine the actual cause of an infant's crying or replace appropriate care.

## Model

Audio is converted to 16 kHz mono with Librosa. YAMNet extracts embeddings, which are averaged into a 1024-dimensional vector and passed to two classifier heads:

- `cry_output`: binary cry detection (sigmoid).
- `reason_output`: nine-class classification (softmax).

The original dataset contains approximately 1,000 recordings across the following classes: `hungry`, `bellypain`, `tired`, `cold_hot`, `discomfort`, `burping`, `laugh`, `silence`, `noise`. Labels are encoded alphabetically by scikit-learn and saved in `classes.npy`; inference uses that file to interpret model outputs.

## Setup

The trained weights and class labels are not included. The web interface starts without them, but analysis returns HTTP 503 until they are present.

### Docker

Place `bebek_uyku_modeli.h5` and `classes.npy` in `models/`, or first train the model using the steps below.

```bash
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000). The host port is configured in `docker-compose.yml`.

### Local Python

Create and activate a Python 3.11 virtual environment (on Windows, use `venv\Scripts\activate`).

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the trained files in the project root, or set the environment variables `MODEL_YOLU` and `SINIF_YOLU` to their paths.

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000). Compressed audio formats may also require FFmpeg on the host.

## API

| Endpoint | Description |
| --- | --- |
| GET / | Audio upload form |
| POST /analyze | Multipart audio upload using the `file` field |
| GET /health | Process liveness (not model readiness) |

Supported extensions: `.wav`, `.ogg`, `.flac`, `.mp3`, `.m4a`, `.aiff`, `.aif`. Uploads are limited to a 32 MB request and 120 seconds of audio.

```bash
curl -F "file=@sample.wav" http://localhost:8000/analyze
```

The JSON response contains `is_crying`, `crying_probability`, `top_reason`, and all nine class scores in `probabilities`. A high crying score alone does not justify a reason prediction: `top_reason` is null unless the binary head detects crying and the highest scoring class belongs to the cry classes. Scores are uncalibrated estimates.

## Training

Arrange original recordings (`.wav` or `.ogg`) into class directories beneath `dataset/`:

```
dataset/
├── hungry/
├── bellypain/
├── tired/
├── cold_hot/
├── discomfort/
├── burping/
├── laugh/
├── silence/
└── noise/
```

```bash
export DATASET_PATH=./dataset
python ses_isleme.py
```

Training creates `bebek_uyku_modeli.h5`, `classes.npy`, `split_manifest.json` and `test_metrics.json`. Copy the first two files to `models/` for Docker.

Recordings are split into training, validation and test sets (approximately 70/15/15 per class). Exact duplicates and legacy augmented files with `_aug_noise` or `_aug_shift` suffixes are excluded. At least three distinct recordings per class are needed. Noise and time-shift augmentation are applied only to the training recordings in the noise class; disable them with `AUGMENT_NOISE=0`. Recordings from the same infant or session should be kept in a single partition by curating the input data, since exact-file deduplication alone cannot establish infant independence.

## Results

The original graduation project reported 99.92% binary cry-detection accuracy and 62.35% nine-class accuracy using an 80/20 split. That holdout also served as validation during training, and augmented variants could overlap between partitions, so these figures are not independent test scores.

The revised pipeline reports accuracy, per-class precision, recall, F1, macro averages and confusion matrices for a separate test set. New results require retraining on the original dataset; they have not yet been measured.

## Local testing

Run `python test_et.py` and enter an audio file path for command-line analysis. Live microphone testing requires `pip install sounddevice` (and, on some systems, PortAudio). Run `python canli_test.py` locally rather than inside Docker.

```bash
python -m unittest discover -s tests -v
```

The regression suite covers recording splits, WAV decoding, upload validation, API responses, model construction, training and serialization, and inference using stubbed YAMNet embeddings. Synthetic fixtures test software behavior; they do not establish classification accuracy.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Flask service and inference |
| `ses_isleme.py` | Model training and evaluation |
| `audio_data.py` | Recording validation and partitioning |
| `veri_artir.py` | Audio augmentation |
| `canli_test.py`, `test_et.py` | Local analysis scripts |
| `templates/index.html` | Browser interface |
| `tests/` | Regression tests |

Future work includes mobile integration, smart baby monitors, notifications, data storage and sleep reports. These features are not implemented.

## Project team

Batuhan Göçmen and Muhammed Ali Yetimçok  
Advisor: Asst. Prof. Dr. Hüseyin Parmaksız  
Bilecik Şeyh Edebali University, Faculty of Economics and Administrative Sciences, Department of Management Information Systems (2026)

[MIT License](LICENSE)
