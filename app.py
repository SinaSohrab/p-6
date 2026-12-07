from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"

LOCATIONS = ["مرکز شهر", "شمال شهر", "جنوب شهر", "غرب شهر", "شرق شهر"]

def load_dataset():
    data = []
    with open(DATA_PATH, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        for row in reader:
            data.append([
                float(row["area"]),
                float(row["rooms"]),
                float(row["age"]),
                float(row["floor"]),
                row["location"],
                float(row["price_million"])
            ])
    return data

def make_features(rows):
    numeric = np.array([[r[0], r[1], r[2], r[3]] for r in rows], dtype=float)
    locs = [r[4] for r in rows]
    one_hot = np.array(
        [[1.0 if loc == category else 0.0 for category in LOCATIONS[1:]]
         for loc in locs],
        dtype=float
    )
    return np.column_stack((numeric, one_hot))

def train_model():
    rows = load_dataset()
    X = make_features(rows)
    y = np.array([r[5] for r in rows], dtype=float)

    rng = np.random.default_rng(7)
    indices = rng.permutation(len(y))
    split = int(len(y) * 0.8)
    train_idx, test_idx = indices[:split], indices[split:]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    X_train_design = np.column_stack((np.ones(len(X_train_scaled)), X_train_scaled))
    X_test_design = np.column_stack((np.ones(len(X_test_scaled)), X_test_scaled))

    lam = 0.1
    identity = np.eye(X_train_design.shape[1])
    identity[0, 0] = 0  # عرض از مبدأ جریمه نمی‌شود
    weights = np.linalg.solve(
        X_train_design.T @ X_train_design + lam * identity,
        X_train_design.T @ y_train
    )

    predictions = X_test_design @ weights
    errors = predictions - y_test
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot else 0.0

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_test, predictions, alpha=0.7)
    low = float(min(y_test.min(), predictions.min()))
    high = float(max(y_test.max(), predictions.max()))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual price (million toman)")
    ax.set_ylabel("Predicted price (million toman)")
    ax.set_title("Actual vs Predicted - Test Set")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "static" / "model_performance.png", dpi=130)
    plt.close(fig)

    return {
        "mean": mean, "std": std, "weights": weights,
        "mae": mae, "rmse": rmse, "r2": r2,
        "test_actual": y_test, "test_pred": predictions,
        "train_count": len(train_idx), "test_count": len(test_idx)
    }

MODEL = train_model()

def predict_price(area, rooms, age, floor, location):
    row = [[area, rooms, age, floor, location, 0]]
    x = make_features(row)
    x_scaled = (x - MODEL["mean"]) / MODEL["std"]
    design = np.column_stack((np.ones(1), x_scaled))
    return float((design @ MODEL["weights"])[0])

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    submitted = None
    error = None

    if request.method == "POST":
        try:
            area = float(request.form["area"])
            rooms = int(request.form["rooms"])
            age = int(request.form["age"])
            floor = int(request.form["floor"])
            location = request.form["location"]

            if not (20 <= area <= 500):
                raise ValueError("متراژ باید بین ۲۰ تا ۵۰۰ متر باشد.")
            if not (1 <= rooms <= 10):
                raise ValueError("تعداد اتاق باید بین ۱ تا ۱۰ باشد.")
            if not (0 <= age <= 100):
                raise ValueError("سن بنا باید بین صفر تا ۱۰۰ سال باشد.")
            if not (0 <= floor <= 100):
                raise ValueError("طبقه باید عددی بین صفر تا ۱۰۰ باشد.")
            if location not in LOCATIONS:
                raise ValueError("موقعیت مکانی انتخاب‌شده معتبر نیست.")

            prediction = max(0, predict_price(area, rooms, age, floor, location))
            submitted = {
                "area": area, "rooms": rooms, "age": age,
                "floor": floor, "location": location
            }
        except (ValueError, KeyError) as exc:
            error = str(exc) or "لطفاً مقادیر ورودی را بررسی کنید."

    metrics = {
        "mae": f'{MODEL["mae"]:,.1f}',
        "rmse": f'{MODEL["rmse"]:,.1f}',
        "r2": f'{MODEL["r2"]:.3f}',
        "train_count": MODEL["train_count"],
        "test_count": MODEL["test_count"]
    }
    return render_template(
        "index.html", locations=LOCATIONS, prediction=prediction,
        submitted=submitted, error=error, metrics=metrics
    )

if __name__ == "__main__":
    app.run(debug=True)
