# Dog Symptoms & Skin Disease Prediction

A multimodal veterinary decision-support application that predicts canine diseases and skin conditions from **skin images**, **observable symptoms**, or **both combined**, served through an interactive Flask web interface and a command-line tool.

> **Published Research:** Presented at the **3rd International Conference on Computing Systems and Intelligent Applications (ComSIA-2026)**  
> **Authors:** Fuaad Ahmad & Adhithyan K — Department of Information Technology, St. Joseph's College of Engineering, Chennai

---

## Features

- **Multimodal Diagnosis**: Predict using skin image(s) alone, symptom text alone, or fuse both for a ranked prediction.
- **100% Dataset-Driven**: Predictions are learned directly from the image dataset (`Dogs/`) and symptom dataset (`dog_diseases_large_dataset.csv.xlsx`) with no hardcoded filename or rule-based shortcuts.
- **Interactive Web UI (`app.py`)**:
  - Select files, drag & drop, or paste (`Ctrl+V`) images directly from the clipboard with live thumbnail previews.
  - Enter free-text symptoms (e.g., `itching, redness, bumps, hair loss`).
  - View top predicted disease, confidence score, per-image probabilities, symptom matches, and final fused ranking.
- **CLI Support (`predict.py`)**: Run predictions directly from the terminal for quick testing or scripting.
- **Optional Deep Learning Support**: Automatically uses `models/dog_skin_model.h5` if TensorFlow and a Keras `.h5` model are provided; otherwise uses the scikit-learn visual ensemble (`models/image_model.joblib`).

---

## How It Works

1. **Skin Image Analysis (`image_features.py` + `train.py`)**
   - Extracts visual features from each image: RGB & HSV color histograms, 4×4 spatial grid color statistics, edge/gradient texture histograms, and redness ratios.
   - Classifies images using a soft-voting ensemble (`RandomForestClassifier` + `ExtraTreesClassifier` + `SVC` with `StandardScaler`) trained on the 4-class canine skin dataset in `Dogs/`:
     - `Bacterial dermatosis` (97 images)
     - `Fungal infections` (137 images)
     - `Healthy` (119 images)
     - `Hypersensitivity allergic dermatosis` (89 images)

2. **Symptom Analysis (`predict.py`)**
   - Vectorizes symptom descriptions from `dog_diseases_large_dataset.csv.xlsx` (126 canine diseases) using 1–2 gram TF-IDF and ranks matches by cosine similarity.

3. **Multimodal Fusion (`predict_multimodal`)**
   - Combines image class probabilities and symptom match scores into a unified ranked list (`Final Ranked Predictions`).

---

## Project Structure

```text
.
├── app.py                              # Flask web application & UI
├── predict.py                          # Multimodal inference engine & CLI
├── train.py                            # Image model training & evaluation script
├── image_features.py                   # Visual feature extractor (RGB/HSV/texture)
├── requirements.txt                    # Python dependencies
├── dog_diseases_large_dataset.csv.xlsx # Symptom-to-disease dataset (126 diseases)
├── Dogs/                               # Labeled canine skin image dataset (4 classes)
└── models/
    ├── image_model.joblib              # Trained scikit-learn image ensemble
    └── class_indices.txt               # Class index mapping
```

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/KAdhithyan/dog-disease-prediction.git
cd dog-disease-prediction
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Web Application
```powershell
# Windows
.\.venv\Scripts\python.exe app.py

# macOS / Linux
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

---

## CLI Usage

```powershell
# Predict from image + symptoms
.\.venv\Scripts\python.exe predict.py --image "Dogs\Bacterial_dermatosis\453.jpg" --symptoms "itching redness"

# Predict from image only
.\.venv\Scripts\python.exe predict.py --image "Dogs\Bacterial_dermatosis\453.jpg"

# Predict from symptoms only
.\.venv\Scripts\python.exe predict.py --symptoms "fever vomiting lethargy"
```

---

## Retraining the Image Model

If you add or update images inside `Dogs/`, retrain the model with:
```powershell
.\.venv\Scripts\python.exe train.py
```
This evaluates the model (20% stratified holdout + 5-fold cross-validation) and updates `models/image_model.joblib` and `models/class_indices.txt`.

---

## Disclaimer

This tool is intended for **educational and preliminary decision-support purposes only** and is not a substitute for professional veterinary diagnosis or treatment. Always consult a licensed veterinarian for pet health concerns.
