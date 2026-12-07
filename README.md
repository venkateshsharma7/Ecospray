# EcoSpray

Plant-health analysis and advisory spray-planning for crops.

**Live app:** [ecospray-plant-health.netlify.app](https://ecospray-plant-health.netlify.app/) · **API:** [ecospray.onrender.com](https://ecospray.onrender.com)

EcoSpray now combines an EfficientNet-B0 leaf-disease classifier (38 PlantVillage classes; recorded validation accuracy 99.76%) with visual damage screening and practical field-planning guidance.

Upload a photo of a leaf, and EcoSpray estimates how much of the detected leaf region is damaged, scores the severity, and provides an advisory mixing estimate for the field area and spraying method you choose. A live dashboard tracks results across uploads.

## How it works

1. **Upload**: `POST /upload` accepts a leaf image (max 10 MB).
2. **Analyse**: OpenCV isolates the largest saturated leaf-like region, then mutually exclusive HSV masks measure three kinds of damage as a share of leaf pixels:
   - chewing damage (holes)
   - sucking damage (yellow spots)
   - discoloration (brown patches)
3. **Score**: The combined damaged share becomes a 0–100 severity score.
4. **Recommend**: `GET /pesticide-recommendation?area=<m²>&mode=knapsack|sprayer` turns the latest severity into a dosage.
5. **Track**: Results are stored in MongoDB and served to the dashboard via `/dashboard-data`, `/stats` and `/history`.

Without MongoDB, local development uses process-local memory. Do not use that mode in a multi-worker deployment: results can differ between workers and disappear after restart. The included Procfile requires MongoDB for writes.

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python, Flask, Gunicorn |
| Disease classification | PyTorch, torchvision, EfficientNet-B0 (38 PlantVillage classes) |
| Image analysis | OpenCV, NumPy, Pillow |
| Storage | MongoDB (PyMongo), with in-memory fallback |
| Frontend | Static HTML, CSS and JavaScript on Netlify |
| Deployment | Flask API on Render · frontend on Netlify |

## Run locally

```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
# Add MONGO_URI to .env for persistent local storage.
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

## Configuration and deployment

- `.env` is loaded automatically for local development; platform environment variables take precedence.
- `MONGO_URI` enables persistence. Set `REQUIRE_MONGO=true` in production so data is never silently split across Gunicorn workers or lost after a restart.
- CORS is same-origin by default. For a separately hosted frontend, set `CORS_ALLOWED_ORIGINS` to an explicit comma-separated allowlist.
- Uploads are limited to 10 MB and `MAX_IMAGE_PIXELS` (20,000,000 by default). Images remain in `uploads/`; configure durable storage and a retention policy before a public deployment.

## Train the disease model

EcoSpray includes a transfer-learning pipeline for an EfficientNet-B0 classifier. It accepts any `ImageFolder`-format dataset: the dataset root must contain one subdirectory per crop/disease class. PlantVillage's colour image directory is a suitable initial dataset.

```bash
# Place/download a labelled dataset outside source control, for example:
# data/PlantVillage/color/<class name>/<image>.jpg
python train_disease_model.py --data-dir data/PlantVillage/color --epochs 12
```

The script downloads the pretrained EfficientNet weights on its first run, uses CUDA when available, and writes `models/plant_disease_efficientnet_b0.pt`. On the next app start, `/upload` returns the model's top disease predictions when confidence meets `ML_CONFIDENCE_THRESHOLD`; otherwise it transparently falls back to the existing damage heuristic. The `/health` response reports whether the checkpoint is configured and loaded.

## Limitations and safety

Damage detection uses colour thresholds, not a trained model, so lighting, framing, and leaf colour affect results. It is an estimate, not a diagnosis. Pesticide amounts are generic planning values and must be checked against the product label, target crop/pest, and local regulations before use. The deployed classifier is trained on labelled PlantVillage leaf-disease data; its output is advisory and should be corroborated in the field.
