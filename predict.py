import os
import ast
import argparse
import importlib
import importlib.util
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from image_features import extract_image_features

# Try TensorFlow (optional) — lazy import to avoid static-analysis errors
TF_AVAILABLE = False
load_model = None
load_img = None
img_to_array = None
mobilenet_preprocess = None

try:
    if importlib.util.find_spec("tensorflow") is not None:
        tf = importlib.import_module("tensorflow")
        load_model = tf.keras.models.load_model
        load_img = tf.keras.preprocessing.image.load_img
        img_to_array = tf.keras.preprocessing.image.img_to_array
        mobilenet_preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
        TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# -------- paths --------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "dog_diseases_large_dataset.csv.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TF_MODEL_PATH = os.path.join(MODEL_DIR, "dog_skin_model.h5")
SKLEARN_MODEL_PATH = os.path.join(MODEL_DIR, "image_model.joblib")
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.txt")
IMG_SIZE = (224, 224)


# =====================================
#   TABULAR MODEL (SYMPTOMS)
# =====================================

def load_tabular(csv_or_xlsx_path=CSV_PATH):
    if csv_or_xlsx_path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(csv_or_xlsx_path)
    else:
        df = pd.read_csv(csv_or_xlsx_path)

    df["Symptoms_clean"] = (
        df["Symptoms"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace("/", " ", regex=False)
    )

    return df[["Disease", "Symptoms_clean"]].drop_duplicates().reset_index(drop=True)


def build_symptom_index(df):
    vec = TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b", ngram_range=(1, 2))
    tfidf = vec.fit_transform(df["Symptoms_clean"])
    return vec, tfidf


def predict_from_symptoms(text, df, vec, tfidf):
    text = str(text).lower().strip()
    if not text:
        return []

    qtfidf = vec.transform([text])
    cosine = linear_kernel(qtfidf, tfidf).flatten()
    idx = cosine.argsort()[::-1][:5]

    res = []
    for i in idx:
        score = float(cosine[i])
        if score >= 0.02:
            res.append({"disease": df.loc[i, "Disease"], "score": score})
    return res


# =====================================
#   IMAGE MODEL (DATASET-TRAINED)
# =====================================

def _load_inv_class_map():
    inv_map = {}
    if os.path.exists(CLASS_INDICES_PATH):
        with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
            d = ast.literal_eval(f.read())
            inv_map = {int(v): k for k, v in d.items()}
    return inv_map


def load_image_model():
    inv_map = _load_inv_class_map()

    if TF_AVAILABLE and os.path.exists(TF_MODEL_PATH):
        return ("tf", load_model(TF_MODEL_PATH)), inv_map

    if os.path.exists(SKLEARN_MODEL_PATH):
        return ("sklearn", joblib.load(SKLEARN_MODEL_PATH)), inv_map

    return None, inv_map


def predict_from_image(img_path, model_bundle, inv_map, topk=5):
    if not model_bundle:
        return []

    kind, model = model_bundle
    try:
        if kind == "tf":
            img = load_img(img_path, target_size=IMG_SIZE)
            x = img_to_array(img)
            x = np.expand_dims(x, 0)
            x = mobilenet_preprocess(x)
            pred = model.predict(x, verbose=0)[0]
        else:
            feats = extract_image_features(img_path).reshape(1, -1)
            pred = model.predict_proba(feats)[0]
    except Exception:
        return []

    idx = pred.argsort()[::-1][:topk]
    return [
        {"class": inv_map.get(int(i), str(i)), "prob": float(pred[int(i)])}
        for i in idx
    ]


# =====================================
#   MULTIMODAL PREDICTION
# =====================================

def predict_multimodal(image_paths=None, symptoms_text="", uploaded_names=None):
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    image_paths = image_paths or []
    uploaded_names = uploaded_names or {}

    # Symptoms model (from tabular dataset)
    df = load_tabular()
    vec, tfidf = build_symptom_index(df)
    sym_res = predict_from_symptoms(symptoms_text, df, vec, tfidf)

    # Image model (trained on Dogs/ dataset)
    model_bundle, inv_map = load_image_model()
    if image_paths and model_bundle is None:
        raise RuntimeError(
            "No trained image model found in models/. Run 'python train.py' first."
        )

    per_img = []
    aggregate = defaultdict(float)
    count = 0

    for p in image_paths:
        preds = predict_from_image(p, model_bundle, inv_map)
        display_name = uploaded_names.get(p, os.path.basename(p))
        per_img.append({"image": p, "filename": display_name, "preds": preds})

        for pr in preds:
            aggregate[pr["class"]] += pr["prob"]
        count += 1

    agg_list = []
    if count > 0:
        for cls, score in aggregate.items():
            agg_list.append({"class": cls, "score": score / count})
        agg_list = sorted(agg_list, key=lambda x: x["score"], reverse=True)

    fused = []
    if agg_list and sym_res:
        img_top = agg_list[0]["class"].lower()
        for s in sym_res:
            if s["disease"].lower() == img_top:
                fused = [{"disease": agg_list[0]["class"], "reason": "both", "score": 1.0}]
                break
        if not fused:
            for s in sym_res:
                fused.append({"disease": s["disease"], "reason": "symptom", "score": s["score"] * 0.7})
            for im in agg_list:
                fused.append({"disease": im["class"], "reason": "image", "score": im["score"] * 0.9})
            fused = sorted(fused, key=lambda x: x["score"], reverse=True)[:5]

    elif sym_res:
        fused = [{"disease": s["disease"], "reason": "symptom", "score": s["score"]} for s in sym_res]

    elif agg_list:
        fused = [{"disease": i["class"], "reason": "image", "score": i["score"]} for i in agg_list]

    top = fused[0] if fused else None

    return {
        "symptom_results": sym_res,
        "image_results": {
            "per_image": per_img,
            "aggregate": agg_list,
        },
        "fused": fused,
        "top_pred": top,
    }


# =====================================
#   SIMPLE CLI
# =====================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", nargs="+", help="Path(s) to dog skin image(s)")
    p.add_argument("--symptoms", default="", help="Comma/space separated symptoms")
    args = p.parse_args()

    paths = args.image or []
    out = predict_multimodal(paths, args.symptoms or "")

    top = out["top_pred"]

    print("\n=== PREDICTION ===")
    if top:
        print("Predicted Disease:", top["disease"])
        print("Confidence:", f"{top['score'] * 100:.1f}%")
        if out["fused"]:
            print("\nTop Ranked Predictions:")
            for item in out["fused"]:
                print(f"  - {item['disease']} — {item['score'] * 100:.1f}% ({item['reason']})")
    else:
        print("No disease predicted.")


if __name__ == "__main__":
    main()
