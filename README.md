# AI-Based Missing Person Detection System

An AI-powered facial recognition prototype designed to assist in identifying possible missing-person matches from uploaded images and prerecorded video footage.

The system uses InsightFace for face detection and feature extraction, cosine similarity for facial embedding comparison, and SQLite for storing registered reference embeddings.

## Features

- **Face Detection:** Detects multiple faces in uploaded images using InsightFace.
- **Face Registration:** Registers individuals by extracting and storing facial embeddings.
- **Image-Based Matching:** Compares detected faces against registered reference embeddings.
- **Top-K Candidate Ranking:** Returns ranked possible matches based on cosine similarity.
- **Video Scanning:** Processes prerecorded video footage at regular frame intervals.
- **Timestamp Extraction:** Records the timestamp at which a possible match is detected.
- **Evidence Capture:** Saves video frames associated with possible matches.
- **SQLite Database:** Stores registered names and facial embeddings locally.
- **Streamlit Interface:** Provides an interactive interface for registration and scanning.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| InsightFace | Face detection and embedding extraction |
| OpenCV | Image and video processing |
| NumPy | Vector operations and cosine similarity |
| SQLite | Local database |
| Streamlit | User interface |
| ONNX Runtime | Model inference |

## How It Works

1. A reference photograph is uploaded and processed using InsightFace.
2. The system extracts a facial embedding.
3. The embedding is stored in the local SQLite database.
4. During image or video scanning, detected faces are converted into embeddings.
5. The extracted embeddings are compared against stored reference embeddings using cosine similarity.
6. Possible matches are ranked and presented for human review.
7. For video matches, the system records a timestamp and saves an evidence frame.

## Video Processing

The video scanner uses OpenCV to read prerecorded video footage.

Instead of processing every frame, it samples every 15th frame to reduce computational workload.

For each detected face, the system:
- Extracts its facial embedding.
- Searches for a possible match in the database.
- Records the first detected match for each registered name.
- Saves the corresponding evidence frame and timestamp.

## Project Structure

```text
missing-person-system/
│
├── app/
│   ├── app.py
│   ├── database.py
│   ├── matcher.py
│   ├── scan_image.py
│   ├── scan_video.py
│   ├── test_database.py
│   ├── test_matcher.py
│   ├── test_face.py
│   ├── register_test.py
│   └── search_test.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

Local databases, photographs, videos, and scan evidence are excluded from the public repository.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd missing-person-system
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
cd app
streamlit run app.py
```

## Limitations

- This is a prototype, not a production-ready identification system.
- Matching thresholds require further empirical validation.
- Similarity scores are not probabilities or verified identity confidence.
- False positives and false negatives are possible.
- Video processing is designed for prerecorded footage, not real-time CCTV.
- Results require human verification before any action is taken.
- Performance depends on image quality, lighting, face angle, and hardware.

## Future Improvements

- Improve identity management using unique person IDs.
- Support multiple reference photographs per registered individual.
- Evaluate and calibrate matching thresholds using a representative dataset.
- Improve video processing performance.
- Add stronger validation, logging, and automated tests.
- Improve evidence management and reporting.

## Responsible Use

This project is an experimental prototype intended for educational and research purposes.

Facial similarity results must not be treated as confirmed identities. Biometric data should be handled securely, and reference photographs should only be used with appropriate authorization and consent.

Human verification is essential for every possible match.

---

**Developed as an AI and computer vision project using Python, InsightFace, OpenCV, and SQLite.**