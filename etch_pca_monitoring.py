import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
SEED = 42
CONFIDENCE = 0.99
SOURCE = Path("Etch.csv")
raw = pd.read_csv(SOURCE)
raw.columns = [column.strip() for column in raw.columns]
raw["NG"] = (raw["Y"] > 400).astype(int)
raw["source_row"] = np.arange(1, len(raw) + 1)
numeric_columns = list(raw.select_dtypes(include=[np.number]).columns)
excluded = {"Y", "NG", "source_row", "Chamber ID"}
features = [
    column for column in numeric_columns
    if column not in excluded and raw[column].nunique() > 1
]
normal = raw.loc[raw["NG"] == 0].copy()
abnormal = raw.loc[raw["NG"] == 1].copy()
normal_train, normal_remaining = train_test_split(
    normal, test_size=0.40, random_state=SEED,
    stratify=normal["EQP_ID"],
)
normal_calibration, normal_test = train_test_split(
    normal_remaining, test_size=0.50, random_state=SEED,
    stratify=normal_remaining["EQP_ID"],
)
scaler = StandardScaler().fit(normal_train[features])
x_train = scaler.transform(normal_train[features])
x_calibration = scaler.transform(normal_calibration[features])
x_normal_test = scaler.transform(normal_test[features])
x_abnormal = scaler.transform(abnormal[features])
pca = PCA(n_components=0.95, svd_solver="full", random_state=SEED)
pca.fit(x_train)
def monitor(x):
    scores = pca.transform(x)
    residual = x - pca.inverse_transform(scores)
    t2 = np.sum((scores / np.sqrt(pca.explained_variance_)) ** 2, axis=1)
    q = np.sum(residual ** 2, axis=1)
    return t2, q, residual
t2_cal, q_cal, _ = monitor(x_calibration)
t2_normal, q_normal, _ = monitor(x_normal_test)
t2_abnormal, q_abnormal, residual_abnormal = monitor(x_abnormal)
t2_threshold = float(np.quantile(t2_cal, CONFIDENCE))
q_threshold = float(np.quantile(q_cal, CONFIDENCE))
alarm_normal = (t2_normal > t2_threshold) | (q_normal > q_threshold)
alarm_abnormal = (t2_abnormal > t2_threshold) | (q_abnormal > q_threshold)
metrics = {
    "n_components": int(pca.n_components_),
    "variance_retained": float(np.cumsum(pca.explained_variance_ratio_)[-1]),
    "t2_threshold_99": t2_threshold,
    "q_threshold_99": q_threshold,
    "FAR": float(alarm_normal.mean()),
    "FDR": float(alarm_abnormal.mean()),
}
print(json.dumps(metrics, indent=2))
