import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def make_numeric_dataset(
    n_train: int,
    n_test: int = 2000,
    n_features: int = 20,
    seed: int = 42,
):
    """연속형 변수 중심의 이진 분류 데이터셋 생성 (배가 실험용)"""
    X, y = make_classification(
        n_samples=n_train + n_test,
        n_features=n_features,
        n_informative=12,
        n_redundant=4,
        n_clusters_per_class=2,
        random_state=seed,
    )
    X = X.astype(np.float32)
    cols = [f"num_{i}" for i in range(n_features)]

    X_train = pd.DataFrame(X[:n_train], columns=cols)
    y_train = y[:n_train].astype(np.int32)
    X_test = pd.DataFrame(X[n_train:], columns=cols)
    y_test = y[n_train:].astype(np.int32)

    return X_train, y_train, X_test, y_test, []


def make_categorical_dataset(
    n_train: int,
    n_test: int = 2000,
    n_cat: int = 15,
    n_num: int = 5,
    cardinality: int = 20,
    seed: int = 42,
):
    """범주형 변수가 대다수인 치우친 입력 데이터셋 생성"""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test

    data = {}
    signal = np.zeros(n_total, dtype=np.float64)

    # 연속형 변수 생성
    for i in range(n_num):
        col_val = rng.normal(0.0, 1.0, size=n_total).astype(np.float32)
        data[f"num_{i}"] = col_val
        weight = rng.uniform(-0.8, 0.8)
        signal += weight * col_val

    # 편향된 분포를 가진 범주형 변수 생성
    ranks = np.arange(1, cardinality + 1, dtype=np.float64)
    probs = (1.0 / (ranks ** 0.7))
    probs /= probs.sum()

    cat_cols = []
    for i in range(n_cat):
        col_name = f"cat_{i}"
        cat_cols.append(col_name)
        cat_val = rng.choice(cardinality, size=n_total, p=probs).astype(np.int32)
        data[col_name] = cat_val

        # 범주별 고유 가중치로 학습 가능한 비선형 신호 생성
        cat_effects = rng.normal(0.0, 0.6, size=cardinality)
        signal += cat_effects[cat_val]

    # 노이즈 추가 후 중앙값 기준 이진 라벨 생성
    signal += rng.normal(0.0, 1.5, size=n_total)
    y = (signal > np.median(signal)).astype(np.int32)

    df = pd.DataFrame(data)
    X_train = df.iloc[:n_train].reset_index(drop=True)
    y_train = y[:n_train]
    X_test = df.iloc[n_train:].reset_index(drop=True)
    y_test = y[n_train:]

    return X_train, y_train, X_test, y_test, cat_cols


def load_scenario_data(scenario: str, n_train: int, seed: int = 42):
    if scenario == "numeric_scaling":
        return make_numeric_dataset(n_train=n_train, seed=seed)
    elif scenario == "categorical_skewed":
        return make_categorical_dataset(n_train=n_train, seed=seed)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
