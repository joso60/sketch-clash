import json
import os
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "shared_dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42


def load_shared_data():
    """Load the pre-split shared dataset without re-splitting."""
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    with open(os.path.join(DATA_DIR, "classes.json"), "r", encoding="utf-8") as f:
        classes = json.load(f)
    return X_train, X_test, y_train, y_test, classes


def plot_sample_predictions(X_test, y_test, y_pred, y_proba, out_path):
    """Save a clean, presentation-ready grid of 6 correct and 6 misclassified predictions."""
    correct_idx = np.where(y_test == y_pred)[0]
    wrong_idx = np.where(y_test != y_pred)[0]

    rng = np.random.RandomState(RANDOM_STATE)
    chosen_correct = rng.choice(correct_idx, size=min(6, len(correct_idx)), replace=False)
    chosen_wrong = rng.choice(wrong_idx, size=min(6, len(wrong_idx)), replace=False)

    fig, axes = plt.subplots(2, 6, figsize=(16, 7.2), facecolor="#ffffff")
    fig.subplots_adjust(top=0.78, bottom=0.05, left=0.03, right=0.97, hspace=0.58, wspace=0.18)

    fig.suptitle(
        "Random Forest — Sample Test Predictions (Test Set: 2,400 Sketches)",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    fig.text(0.5, 0.885, "Correct Predictions", ha="center", fontsize=12.5, fontweight="bold", color="#15803d")
    fig.text(0.5, 0.425, "Misclassified Predictions (Error Analysis)", ha="center", fontsize=12.5, fontweight="bold", color="#b91c1c")

    def _style_cell(ax, idx, border_color, title_color):
        img = X_test[idx].reshape(28, 28)
        conf = float(np.max(y_proba[idx])) * 100
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"True: {y_test[idx]}\nPred: {y_pred[idx]} ({conf:.0f}%)",
            color=title_color,
            fontsize=10,
            fontweight="bold",
            pad=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.5)

    for col, idx in enumerate(chosen_correct):
        _style_cell(axes[0, col], idx, "#16a34a", "#15803d")

    for col in range(6):
        if col < len(chosen_wrong):
            _style_cell(axes[1, col], chosen_wrong[col], "#dc2626", "#b91c1c")
        else:
            axes[1, col].axis("off")

    plt.savefig(out_path, dpi=200, facecolor="#ffffff")
    plt.close(fig)


def main():
    print("=" * 60)
    print("Sketch Clash (CPCS-331) — Student 2: Random Forest Training")
    print("=" * 60)

    X_train, X_test, y_train, y_test, classes = load_shared_data()
    print(f"Classes: {classes}")
    print(f"X_train: {X_train.shape}, dtype={X_train.dtype}, range=[{X_train.min()}, {X_train.max()}]")
    print(f"X_test:  {X_test.shape}, dtype={X_test.dtype}, range=[{X_test.min()}, {X_test.max()}]")

    # Tune hyperparameters using 3-Fold Stratified CV on X_train only
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 25],
        "max_features": ["sqrt", 0.1],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    print("\nRunning 3-Fold Cross-Validation on X_train...")
    t0 = time.time()
    grid = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)
    train_seconds = time.time() - t0

    best_rf = grid.best_estimator_
    print(f"\nBest Params (Train CV only): {grid.best_params_}")
    print(f"Best CV Train Accuracy:      {grid.best_score_ * 100:.2f}%")
    print(f"Training & Tuning Time:      {train_seconds:.2f}s")

    # Final evaluation once on X_test and y_test
    t1 = time.time()
    y_pred = best_rf.predict(X_test)
    y_proba = best_rf.predict_proba(X_test)
    infer_seconds = time.time() - t1

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro")
    rec_macro = recall_score(y_test, y_pred, average="macro")
    f1_macro = f1_score(y_test, y_pred, average="macro")
    report_str = classification_report(y_test, y_pred, labels=classes, target_names=classes, digits=4)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    print("\n" + "=" * 60)
    print("Final Test Set Evaluation (2400 images):")
    print(f"  Accuracy:        {acc * 100:.2f}%")
    print(f"  Macro Precision: {prec_macro * 100:.2f}%")
    print(f"  Macro Recall:    {rec_macro * 100:.2f}%")
    print(f"  Macro F1-Score:  {f1_macro * 100:.2f}%")
    print(f"  Inference Time:  {infer_seconds:.3f}s for {len(X_test)} images")
    print("\nClassification Report:")
    print(report_str)
    print("=" * 60)

    # Save trained model, figures, and summary reports
    model_path = os.path.join(MODELS_DIR, "random_forest_model.joblib")
    joblib.dump(best_rf, model_path)

    cm_path = os.path.join(RESULTS_DIR, "rf_confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Random Forest Confusion Matrix (Accuracy: {acc * 100:.2f}%)")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)

    samples_path = os.path.join(RESULTS_DIR, "rf_sample_predictions.png")
    plot_sample_predictions(X_test, y_test, y_pred, y_proba, samples_path)

    results_summary = {
        "model": "RandomForestClassifier",
        "best_params": grid.best_params_,
        "cv_train_accuracy": round(float(grid.best_score_), 4),
        "test_accuracy": round(float(acc), 4),
        "test_macro_precision": round(float(prec_macro), 4),
        "test_macro_recall": round(float(rec_macro), 4),
        "test_macro_f1": round(float(f1_macro), 4),
        "train_tuning_seconds": round(train_seconds, 2),
        "test_inference_seconds": round(infer_seconds, 4),
        "classes": classes,
        "random_state": RANDOM_STATE,
    }
    with open(os.path.join(RESULTS_DIR, "rf_results.json"), "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "rf_report.txt"), "w", encoding="utf-8") as f:
        f.write("Random Forest Evaluation Report (CPCS-331 Sketch Clash)\n")
        f.write("=" * 55 + "\n")
        f.write(f"Best Params (Train CV): {grid.best_params_}\n")
        f.write(f"CV Train Accuracy:      {grid.best_score_ * 100:.2f}%\n")
        f.write(f"Test Accuracy:          {acc * 100:.2f}%\n")
        f.write(f"Macro Precision:        {prec_macro * 100:.2f}%\n")
        f.write(f"Macro Recall:           {rec_macro * 100:.2f}%\n")
        f.write(f"Macro F1-Score:         {f1_macro * 100:.2f}%\n\n")
        f.write(report_str)

    print(f"\nSaved model:              {model_path}")
    print(f"Saved confusion matrix:   {cm_path}")
    print(f"Saved sample predictions: {samples_path}")


if __name__ == "__main__":
    main()
