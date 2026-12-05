import os
import ast
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from image_features import extract_image_features


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dogs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
SKLEARN_MODEL_PATH = os.path.join(MODEL_DIR, "image_model.joblib")
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.txt")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def format_class_name(folder_name):
    return folder_name.replace("_", " ").strip()


def load_image_dataset(dataset_dir=DATASET_DIR):
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Image dataset directory not found: {dataset_dir}")

    class_folders = sorted(
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    )
    if not class_folders:
        raise ValueError(f"No class subdirectories found in {dataset_dir}")

    class_indices = {format_class_name(folder): idx for idx, folder in enumerate(class_folders)}

    X_list = []
    y_list = []
    skipped = 0

    for idx, folder in enumerate(class_folders):
        folder_path = os.path.join(dataset_dir, folder)
        for fname in sorted(os.listdir(folder_path)):
            if not fname.lower().endswith(VALID_EXTENSIONS):
                continue
            fpath = os.path.join(folder_path, fname)
            try:
                feats = extract_image_features(fpath)
                X_list.append(feats)
                y_list.append(idx)
            except Exception as exc:
                skipped += 1
                print(f"Skipping unreadable image {fpath}: {exc}")

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int64)
    return X, y, class_indices, skipped


def build_classifier():
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    et = ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    svm = SVC(C=3.0, kernel="rbf", probability=True, random_state=42)
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("svm", svm)],
        voting="soft",
    )
    return Pipeline([("scaler", StandardScaler()), ("clf", ensemble)])


def train_and_save():
    print(f"Loading images from: {DATASET_DIR}")
    X, y, class_indices, skipped = load_image_dataset(DATASET_DIR)
    inv_map = {v: k for k, v in class_indices.items()}
    target_names = [inv_map[i] for i in range(len(class_indices))]

    print(f"Loaded {len(X)} images across {len(class_indices)} classes (skipped {skipped}).")
    for idx, name in inv_map.items():
        print(f"  [{idx}] {name}: {int((y == idx).sum())} images")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    eval_pipe = build_classifier()
    eval_pipe.fit(X_train, y_train)
    y_pred = eval_pipe.predict(X_test)
    holdout_acc = accuracy_score(y_test, y_pred)
    print(f"\nHoldout Test Accuracy (20% split): {holdout_acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=target_names))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(build_classifier(), X, y, cv=cv, n_jobs=-1)
    print(f"5-Fold CV Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

    final_pipe = build_classifier()
    final_pipe.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(final_pipe, SKLEARN_MODEL_PATH)
    with open(CLASS_INDICES_PATH, "w", encoding="utf-8") as f:
        f.write(repr(class_indices) + "\n")

    print(f"\nSaved trained image model to: {SKLEARN_MODEL_PATH}")
    print(f"Saved class indices to: {CLASS_INDICES_PATH}")


if __name__ == "__main__":
    train_and_save()
