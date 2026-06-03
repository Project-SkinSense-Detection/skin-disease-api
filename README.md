**Skin Disease Detection API**

A FastAPI service that classifies skin lesion images into medical categories using a pre-trained TensorFlow/Keras model. The API accepts an image upload and returns the predicted class, confidence, and top-3 predictions.
rapid prototyping, research demos, automated inference in pipelines (not a medical diagnosis substitute).

**Project Structure**
- **`main.py`**: FastAPI application and inference endpoint ([main.py](main.py#L1)).
- **`models/`**: directory for storing model artifacts (e.g. `best_model.keras`).
- **`models/model_architecture.py`**: model architecture / helper classes used when loading the model.
- **`pyproject.toml`**: project metadata and (optional) dependency configuration.

**Prerequisites**
- Python 3.12 recommended.
- A GPU-enabled environment is optional but useful for performance when using TensorFlow.
- Place your trained model at `models/best_model.keras` before running the server.

**Install & Setup**
1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate # for macOS or Linux
venv\Scripts\activate # for windows
```

2. Install required packages (example):

```bash
pip install .
#or
pip install -r requirements.txt
```

**Run the API (development)**
- Start the server with Uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- The inference endpoint will be available at `http://localhost:8000/predict`.

**Example: Call the API**

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@/path/to/image.jpg"
```

Response (example):

```json
{
	"class": "Acne",
	"confidence": 96.67,
	"top_3_predictions": [
		{"class": "Acne", "confidence": 96.67},
		{"class": "Melanoma", "confidence": 3.01},
		{"class": "Seborrheic Keratosis", "confidence": 0.26}
	]
}
```