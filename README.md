# Sketch Clash (CPCS-331)

Interactive sketch-recognition web application and model comparison comparing **K-Nearest Neighbours (`K=1`)** and **Random Forest (`200` trees)** on `12,000` balanced `28x28` drawings from Google's **Quick, Draw!** dataset (`apple`, `cat`, `house`, `car`, `tree`, `fish`).

## Team
- **Amro Khaled Lamfon** (`2437086`) — Data Preparation & KNN (`89.38%` test accuracy)
- **Suhaib Muneer Babgi** (`2438110`) — Random Forest (`89.88%` test accuracy) & Live Web Demo
- **Naif Algeregri** (`2339769`) — Literature Review, Final Report & Presentation

## Quick Start (Run Locally)

```bash
pip install -r requirements.txt
python app_sketch_clash.py
```

Then open `http://127.0.0.1:7861` in your browser.

## Repository Structure
- `app_sketch_clash.py` — FastAPI + HTML5 Canvas live web demo running both Random Forest and KNN side-by-side.
- `train_random_forest.py` — 3-Fold Stratified CV tuning and held-out evaluation script for Random Forest.
- `models/` — Saved `random_forest_model.joblib` and `knn_model.pkl` classifiers (`scikit-learn==1.9.1`).
- `shared_dataset/` — Stratified 80/20 split (`X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`, `classes.json`).
- `results/` — Confusion matrix, sample predictions, and evaluation metrics.
