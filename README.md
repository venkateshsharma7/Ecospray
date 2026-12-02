# EcoSpray

Image-based pest-damage detection and pesticide dosage recommendation for crops.

Upload a photo of a leaf, and EcoSpray estimates how much of it is damaged, scores the severity, and recommends a pesticide quantity for the field area and spraying method you choose. A live dashboard tracks severity across uploads.

## How it works

1. **Upload**: `POST /upload` accepts a leaf image (max 10 MB).
2. **Analyse**: OpenCV colour masks in HSV space measure three kinds of damage as a share of leaf pixels:
   - chewing damage (holes)
   - sucking damage (yellow spots)
   - discoloration (brown patches)
3. **Score**: The combined damaged share becomes a 0–100 severity score.
4. **Recommend**: `GET /pesticide-recommendation?area=<m²>&mode=knapsack|sprayer` turns the latest severity into a dosage.
5. **Track**: Results are stored in MongoDB and served to the dashboard via `/dashboard-data`, `/stats` and `/history`.

If MongoDB is not configured, the app runs with in-memory storage.

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python, Flask, Gunicorn |
| Image analysis | OpenCV, NumPy, Pillow |
| Storage | MongoDB (PyMongo), with in-memory fallback |
| Frontend | HTML, CSS, JavaScript (Jinja template) |
| Deployment | Procfile for Railway / Render |

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional: add your MongoDB URI
python app.py
```

Open http://localhost:5000.

## API

| Method | Route | Purpose |
|---|---|---|
| POST | `/upload` | Upload and analyse an image |
| GET | `/latest-severity` | Most recent severity result |
| GET | `/pesticide-recommendation` | Dosage for an area and spraying mode |
| GET | `/dashboard-data` | Combined stats and history for the dashboard |
| GET | `/stats` · `/history` | Aggregate stats and past analyses |
| GET | `/health` | Health check |

## Limitations

Damage detection uses colour thresholds, not a trained model, so lighting and leaf colour affect the results. A natural next step is a CNN trained on a labelled leaf-disease dataset.
