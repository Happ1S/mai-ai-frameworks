"""Общие функции для лабораторных работ 1–5: загрузка признаков, честные сплиты по диктору и метрики.

Признаки извлечены в лабе 1 (см. notebooks/01_knn.ipynb) и лежат в папке data/ (в Git не входят).
Сплиты в точности повторяют лабу 1, чтобы результаты всех алгоритмов можно было сравнивать.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 0


def load_clf(data_dir=DATA_DIR):
    """Классификация эмоций (Dusha). Возвращает словарь с данными и сплитами из лабы 1."""
    X_mfcc = np.load(Path(data_dir) / "X_mfcc.npy")                    # (13498, 40) MFCC mean/std
    y = np.load(Path(data_dir) / "y_labels.npy", allow_pickle=True)     # эмоции
    groups = np.load(Path(data_dir) / "groups.npy", allow_pickle=True)  # source_id диктора
    X_ext = np.load(Path(data_dir) / "X_ext.npy")                      # (13299, 112) расширенные признаки

    # п.2 лабы 1: случайный (нечестный) сплит на всех 13498 клипах
    Xtr, Xte, ytr, yte = train_test_split(X_mfcc, y, test_size=0.2, stratify=y, random_state=SEED)

    # п.3 лабы 1: убираем клипы без source_id и режем по диктору
    mask = pd.notna(groups)
    Xm, ym, gm = X_mfcc[mask], y[mask], groups[mask]
    assert len(X_ext) == len(ym), "X_ext должен быть выровнен с клипами, у которых есть source_id"
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(Xm, ym, groups=gm))
    return {
        "random": (Xtr, Xte, ytr, yte),
        "honest": {"X_mfcc": Xm, "X_ext": X_ext, "y": ym, "groups": gm, "train_idx": tr, "test_idx": te},
        "classes": np.unique(y),
    }


def load_reg(data_dir=DATA_DIR):
    """Регрессия возраста (Common Voice RU). Возвращает словарь с данными и сплитами из лабы 1."""
    Xr = np.load(Path(data_dir) / "Xr.npy")                             # (12000, 40) MFCC mean/std
    yr = np.load(Path(data_dir) / "yr.npy").astype(float)               # возраст (середина бакета)
    gr = np.load(Path(data_dir) / "groups_r.npy", allow_pickle=True)    # client_id диктора
    Xa = np.load(Path(data_dir) / "Xr_age_partial.npy", allow_pickle=True).astype(float)  # (12000, 35)
    assert Xa.shape[0] == len(yr), "возрастные признаки должны быть выровнены с Xr"
    Xa_only = Xa[:, 26:]  # последние 9 колонок: f0_mean, f0_std, jitter, shimmer, speech_rate, centroid_mean/std, rolloff, flatness

    # п.2 лабы 1: случайный (нечестный) сплит
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
    # п.3 лабы 1: сплит по диктору
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(Xr, yr, groups=gr))
    return {"random": (Xtr, Xte, ytr, yte), "X_mfcc": Xr, "X_age": Xa, "X_age_only": Xa_only,
            "y": yr, "groups": gr, "train_idx": tr, "test_idx": te}


def clf_metrics(y_true, y_pred):
    """Метрики классификации: accuracy и macro F1 (классы несбалансированы)."""
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}


def reg_metrics(y_true, y_pred):
    """Метрики регрессии: MAE (годы), RMSE и R²."""
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred)}


def evaluate_cv_reg(make_model, X, y, groups, n_splits=5, transform=None):
    """Честная оценка регрессии: среднее по GroupKFold(5), как evaluate_honest в лабе 1.

    make_model — функция без аргументов, возвращающая новую модель с fit/predict.
    transform — необязательная функция признаков, обучаемая внутри фолда (fit/transform), например PolynomialFeatures.
    """
    maes, rmses, r2s = [], [], []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=groups):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        if transform is not None:
            tf = transform().fit(Xtr)
            Xtr, Xte = tf.transform(Xtr), tf.transform(Xte)
        pred = make_model().fit(Xtr, y[tr]).predict(Xte)
        m = reg_metrics(y[te], pred)
        maes.append(m["MAE"]); rmses.append(m["RMSE"]); r2s.append(m["R2"])
    return {"MAE": float(np.mean(maes)), "RMSE": float(np.mean(rmses)), "R2": float(np.mean(r2s))}
