import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

# 실행 위치에 관계없이 같은 폴더의 dataset.py를 불러올 수 있도록 경로 추가
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
sys.path.insert(0, str(CURRENT_DIR))

from project.src.dataset import load_scenario_data  # noqa: E402

warnings.filterwarnings("ignore")

# 통제 하이퍼파라미터 (세 모델 동일 조건)
N_ESTIMATORS = 50
MAX_DEPTH = 6
LEARNING_RATE = 0.1
SEED = 42

MODELS = ["XGBoost_Exact", "LightGBM_Hist", "CatBoost_Oblivious"]


def prepare_and_fit(model_name: str, X_train, y_train, X_test, cat_cols, seed: int):
    """모델별 입력 형식 맞춤 + 학습 수행 및 (전처리시간, 학습시간, 예측확률) 반환"""
    t0 = time.perf_counter()

    if model_name == "XGBoost_Exact":
        if cat_cols:
            # XGBoost Exact Greedy는 범주형 직접 분할 불가 -> One-Hot Encoding 필요
            encoder = OneHotEncoder(
                sparse_output=False, handle_unknown="ignore", dtype=np.float32
            )
            num_cols = [c for c in X_train.columns if c not in cat_cols]
            X_tr_cat = encoder.fit_transform(X_train[cat_cols])
            X_te_cat = encoder.transform(X_test[cat_cols])
            X_tr_in = np.hstack([X_train[num_cols].to_numpy(dtype=np.float32), X_tr_cat])
            X_te_in = np.hstack([X_test[num_cols].to_numpy(dtype=np.float32), X_te_cat])
        else:
            X_tr_in = X_train.to_numpy(dtype=np.float32)
            X_te_in = X_test.to_numpy(dtype=np.float32)

        t1 = time.perf_counter()
        model = XGBClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            learning_rate=LEARNING_RATE,
            tree_method="exact",
            n_jobs=1,
            random_state=seed,
            eval_metric="logloss",
            verbosity=0,
        )
        model.fit(X_tr_in, y_train)
        t2 = time.perf_counter()
        y_prob = model.predict_proba(X_te_in)[:, 1]

    elif model_name == "LightGBM_Hist":
        X_tr_in = X_train.copy()
        X_te_in = X_test.copy()
        for c in cat_cols:
            X_tr_in[c] = X_tr_in[c].astype("category")
            X_te_in[c] = pd.Categorical(
                X_te_in[c], categories=X_tr_in[c].cat.categories
            )

        t1 = time.perf_counter()
        model = LGBMClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            num_leaves=2**MAX_DEPTH,
            learning_rate=LEARNING_RATE,
            max_bin=255,
            n_jobs=1,
            random_state=seed,
            verbose=-1,
            force_col_wise=True,
        )
        model.fit(X_tr_in, y_train)
        t2 = time.perf_counter()
        y_prob = model.predict_proba(X_te_in)[:, 1]

    elif model_name == "CatBoost_Oblivious":
        X_tr_in = X_train
        X_te_in = X_test

        t1 = time.perf_counter()
        model = CatBoostClassifier(
            iterations=N_ESTIMATORS,
            depth=MAX_DEPTH,
            learning_rate=LEARNING_RATE,
            thread_count=1,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
        if cat_cols:
            model.fit(X_tr_in, y_train, cat_features=cat_cols)
        else:
            model.fit(X_tr_in, y_train)
        t2 = time.perf_counter()
        y_prob = model.predict_proba(X_te_in)[:, 1]

    else:
        raise ValueError(f"Unknown model: {model_name}")

    prep_ms = (t1 - t0) * 1000.0
    fit_ms = (t2 - t1) * 1000.0
    return prep_ms, fit_ms, y_prob


def run_memory_worker(model_name: str, scenario: str, size: int):
    """격리된 단일 서브프로세스 안에서 C++ 포함 최대 RSS 메모리 증가량(MB) 측정"""
    X_train, y_train, X_test, y_test, cat_cols = load_scenario_data(
        scenario=scenario, n_train=size, seed=SEED
    )
    gc.collect()

    proc = psutil.Process(os.getpid())
    base_rss = proc.memory_info().rss
    peak_rss = base_rss
    stop_event = threading.Event()

    def monitor():
        nonlocal peak_rss
        while not stop_event.is_set():
            rss = proc.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss
            time.sleep(0.005)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    try:
        prepare_and_fit(model_name, X_train, y_train, X_test, cat_cols, seed=SEED)
        rss_after = proc.memory_info().rss
        if rss_after > peak_rss:
            peak_rss = rss_after
    finally:
        stop_event.set()
        t.join(timeout=1.0)

    delta_mb = max(0.0, (peak_rss - base_rss) / (1024 * 1024))
    print(json.dumps({"peak_mem_mb": round(delta_mb, 2)}))


def measure_peak_memory_isolated(model_name: str, scenario: str, size: int) -> float:
    """별도 프로세스를 띄워 이전 모델의 메모리 잔여 영향 없이 최대 메모리 측정"""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mem-worker",
        "--model",
        model_name,
        "--scenario",
        scenario,
        "--size",
        str(size),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    last_line = res.stdout.strip().splitlines()[-1]
    return float(json.loads(last_line)["peak_mem_mb"])


def run_benchmark(quick: bool = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if quick:
        # 10~20초 내 동작 확인용 빠른 테스트 설정
        scenarios = {
            "numeric_scaling": [1000, 2000, 4000, 8000],
            "categorical_skewed": [2000, 4000],
        }
        repeats = 2
    else:
        # 최종 보고서용 본 실험 설정 (배가 실험 + 범주형 편향 실험)
        scenarios = {
            "numeric_scaling": [2500, 5000, 10000, 20000, 40000, 80000],
            "categorical_skewed": [5000, 10000, 20000, 40000],
        }
        repeats = 5

    raw_rows = []
    summary_rows = []

    print("=" * 98)
    print(
        f"Benchmark Config | trees={N_ESTIMATORS}, max_depth={MAX_DEPTH}, "
        f"single_thread=True, repeats={repeats}, quick={quick}"
    )
    print("=" * 98)

    for scenario, sizes in scenarios.items():
        print(f"\n[Scenario: {scenario}]")
        header = (
            f"{'Model':<19} | {'N':>7} | {'Fit(ms)':>10} | {'Std(ms)':>8} | "
            f"{'Total(ms)':>10} | {'Ratio':>6} | {'Mem(MB)':>8} | {'AUC':>6}"
        )
        print(header)
        print("-" * len(header))

        prev_time = {}

        for size in sizes:
            X_train, y_train, X_test, y_test, cat_cols = load_scenario_data(
                scenario=scenario, n_train=size, seed=SEED
            )

            for model_name in MODELS:
                prep_times = []
                fit_times = []
                total_times = []
                aucs = []
                accs = []

                for r in range(repeats):
                    gc.collect()
                    prep_ms, fit_ms, y_prob = prepare_and_fit(
                        model_name=model_name,
                        X_train=X_train,
                        y_train=y_train,
                        X_test=X_test,
                        cat_cols=cat_cols,
                        seed=SEED + r,
                    )
                    total_ms = prep_ms + fit_ms
                    auc = roc_auc_score(y_test, y_prob)
                    acc = accuracy_score(y_test, (y_prob >= 0.5).astype(int))

                    prep_times.append(prep_ms)
                    fit_times.append(fit_ms)
                    total_times.append(total_ms)
                    aucs.append(auc)
                    accs.append(acc)

                    raw_rows.append(
                        {
                            "scenario": scenario,
                            "model": model_name,
                            "n_train": size,
                            "repeat": r + 1,
                            "prep_ms": round(prep_ms, 3),
                            "fit_ms": round(fit_ms, 3),
                            "total_ms": round(total_ms, 3),
                            "roc_auc": round(auc, 4),
                            "accuracy": round(acc, 4),
                        }
                    )

                # 격리된 서브프로세스로 최대 메모리 증가량 측정
                peak_mem_mb = measure_peak_memory_isolated(model_name, scenario, size)

                mean_fit = float(np.mean(fit_times))
                std_fit = float(np.std(fit_times))
                mean_prep = float(np.mean(prep_times))
                mean_total = float(np.mean(total_times))
                mean_auc = float(np.mean(aucs))
                mean_acc = float(np.mean(accs))

                # 배가 실험 비율 계산: T(2N) / T(N)
                if model_name in prev_time and prev_time[model_name] > 0:
                    doubling_ratio = mean_total / prev_time[model_name]
                    ratio_str = f"{doubling_ratio:5.2f}x"
                else:
                    doubling_ratio = np.nan
                    ratio_str = "   -  "
                prev_time[model_name] = mean_total

                summary_rows.append(
                    {
                        "scenario": scenario,
                        "model": model_name,
                        "n_train": size,
                        "prep_ms_mean": round(mean_prep, 2),
                        "fit_ms_mean": round(mean_fit, 2),
                        "fit_ms_std": round(std_fit, 2),
                        "total_ms_mean": round(mean_total, 2),
                        "doubling_ratio": (
                            round(doubling_ratio, 2)
                            if not np.isnan(doubling_ratio)
                            else np.nan
                        ),
                        "peak_mem_mb": round(peak_mem_mb, 2),
                        "roc_auc": round(mean_auc, 4),
                        "accuracy": round(mean_acc, 4),
                    }
                )

                print(
                    f"{model_name:<19} | {size:>7,d} | {mean_fit:>10.2f} | "
                    f"{std_fit:>8.2f} | {mean_total:>10.2f} | {ratio_str:>6} | "
                    f"{peak_mem_mb:>8.2f} | {mean_auc:>6.4f}"
                )

    raw_df = pd.DataFrame(raw_rows)
    summary_df = pd.DataFrame(summary_rows)

    raw_path = RESULTS_DIR / "benchmark_raw.csv"
    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 98)
    print(f"Saved raw results     -> {raw_path}")
    print(f"Saved summary results -> {summary_path}")
    print("=" * 98)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GBDT Split-Finding Algorithm Benchmark"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="빠른 정상 동작 확인용 소규모 벤치마크 실행",
    )
    parser.add_argument("--mem-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--scenario", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.mem_worker:
        run_memory_worker(args.model, args.scenario, args.size)
    else:
        run_benchmark(quick=args.quick)
