import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

import gc
import json
import sys
import time
import warnings
import platform
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    brier_score_loss
)

from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_Classifier

warnings.filterwarnings("ignore")
np.random.seed(42)


class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        try:
            self.log.close()
        except Exception:
            pass


DATA_FILES = {
    "missing_90": "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only/simulated_missing_rate_90.csv"
}

BASE_OUTPUT_DIR = "/root/autodl-fs/Tab/realmlp_compare_across_missing_no_label_panel_only"
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

N_SPLITS = 10
RANDOM_STATE = 42

EXPERIMENT_NAME = "realmlp_missing_benchmark"
RUN_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = os.path.join(BASE_OUTPUT_DIR, "realmlp_missing_benchmark_20260910_165753")
os.makedirs(RUN_DIR, exist_ok=True)

LOG_PATH = os.path.join(RUN_DIR, "run.log")
CONFIG_PATH = os.path.join(RUN_DIR, "config.json")


def get_gpu_info():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            encoding="utf-8"
        )
        return result.strip()
    except Exception:
        return "GPU information unavailable"


def save_experiment_config():
    config = {
        "experiment_name": EXPERIMENT_NAME,
        "run_time": RUN_TIME,
        "data_files": DATA_FILES,
        "base_output_dir": BASE_OUTPUT_DIR,
        "run_dir": RUN_DIR,
        "model": "RealMLP",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "preprocessing": {
            "imputer": "SimpleImputer(strategy='mean', add_indicator=True)",
            "scaler": "StandardScaler",
            "fit_on": "inner training split only",
            "validation_fraction":0.15
        },
        "metrics": ["Accuracy", "ROC_AUC", "PR_AUC", "Brier"],
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_info": get_gpu_info()
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"实验配置已保存到: {CONFIG_PATH}")


def evaluate_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob)
    }


def total_missing_rate(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = []
    use_cols = [c for c in df.columns if c not in exclude_cols]
    return df[use_cols].isna().mean().mean()


def create_model():
    try:
        return RealMLP_TD_Classifier(
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=RANDOM_STATE
        )
    except TypeError:
        return RealMLP_TD_Classifier(
            random_state=RANDOM_STATE
        )


def run_one_dataset(dataset_name, data_path):
    if not os.path.exists(data_path):
        print(f"[跳过] 文件不存在: {data_path}")
        return None, None, None

    print("\n" + "=" * 90)
    print(f"开始处理数据集: {dataset_name}")
    print(f"文件路径: {data_path}")
    print("=" * 90)

    df = pd.read_csv(data_path)

    if "gender" in df.columns and df["gender"].dtype == "O":
        df["gender"] = df["gender"].map({"M": 1, "F": 0})

    drop_cols = [
        "stay_id", "subject_id", "hadm_id",
        "label", "icu_intime", "time_boundary"
    ]

    X_df = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y = df["label"].copy()

    non_numeric_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()
    if len(non_numeric_cols) > 0:
        raise ValueError(f"{dataset_name} 存在非数值列，需要先处理: {non_numeric_cols}")

    miss_rate = total_missing_rate(df, exclude_cols=drop_cols)

    print(f"样本数: {len(df)}")
    print(f"特征数: {X_df.shape[1]}")
    print(f"正样本比例: {y.mean():.4f}")
    print(f"总缺失率: {miss_rate:.4f}")

    oof_results = pd.DataFrame({
        "true_label": y.values,
        "fold": np.zeros(len(y), dtype=int),
        "prob_realmlp": np.nan
    })

    fold_records = []

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_df, y), start=1):
        print(f"  Fold {fold}/{N_SPLITS}")

        # 外层训练折 / 测试折
        X_train_full = X_df.iloc[train_idx].copy()
        y_train_full = y.iloc[train_idx].copy()

        X_test = X_df.iloc[test_idx].copy()
        y_test = y.iloc[test_idx].copy()

        # 从外层训练折中再划15%验证集，用于RealMLP best-epoch selection
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.15,
            stratify=y_train_full,
            random_state=RANDOM_STATE
        )

        oof_results.loc[test_idx, "fold"] = fold

        # 均值插补 + 缺失指示 + 标准化
        # 所有预处理参数只在内部训练集估计
        preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
            ("scaler", StandardScaler())
        ])

        X_train_processed = preprocessor.fit_transform(X_train)
        X_valid_processed = preprocessor.transform(X_valid)
        X_test_processed = preprocessor.transform(X_test)

        model = create_model()

        # 显式传入验证集，由RealMLP用于best-epoch selection / early stopping
        model.fit(
            X_train_processed,
            y_train,
            X_val=X_valid_processed,
            y_val=y_valid
        )

        prob = model.predict_proba(X_test_processed)[:, 1]

        if np.isnan(prob).any():
            raise ValueError(f"{dataset_name} Fold {fold} 出现 NaN 预测")

        oof_results.loc[test_idx, "prob_realmlp"] = prob

        fold_metrics = evaluate_metrics(y_test, prob)

        fold_records.append({
            "dataset": dataset_name,
            "fold": fold,
            "missing_rate": miss_rate,
            "Accuracy": fold_metrics["Accuracy"],
            "ROC_AUC": fold_metrics["ROC_AUC"],
            "PR_AUC": fold_metrics["PR_AUC"],
            "Brier": fold_metrics["Brier"]
        })

        del model
        gc.collect()
        torch.cuda.empty_cache()

    final_metrics = evaluate_metrics(
        oof_results["true_label"].values,
        oof_results["prob_realmlp"].values
    )

    fold_df = pd.DataFrame(fold_records)

    summary_df = pd.DataFrame([{
        "dataset": dataset_name,
        "missing_rate": miss_rate,
        "model": "RealMLP",
        "Accuracy": final_metrics["Accuracy"],
        "ROC_AUC": final_metrics["ROC_AUC"],
        "PR_AUC": final_metrics["PR_AUC"],
        "Brier": final_metrics["Brier"]
    }])

    oof_path = os.path.join(RUN_DIR, f"oof_{dataset_name}.csv")
    fold_path = os.path.join(RUN_DIR, f"fold_metrics_{dataset_name}.csv")
    summary_path = os.path.join(RUN_DIR, f"summary_{dataset_name}.csv")

    oof_results.to_csv(oof_path, index=False)
    fold_df.to_csv(fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n该数据集最终结果：")
    print(summary_df)

    return oof_results, fold_df, summary_df


def merge_all_results():
    all_fold_results = []
    all_summary_results = []

    for dataset_name in DATA_FILES.keys():
        summary_path = os.path.join(RUN_DIR, f"summary_{dataset_name}.csv")
        fold_path = os.path.join(RUN_DIR, f"fold_metrics_{dataset_name}.csv")

        if os.path.exists(summary_path):
            all_summary_results.append(pd.read_csv(summary_path))

        if os.path.exists(fold_path):
            all_fold_results.append(pd.read_csv(fold_path))

    if len(all_fold_results) > 0:
        all_fold_results_df = pd.concat(all_fold_results, axis=0, ignore_index=True)
        all_fold_results_df.to_csv(
            os.path.join(RUN_DIR, "all_fold_metrics.csv"),
            index=False
        )

    if len(all_summary_results) > 0:
        all_summary_results_df = pd.concat(all_summary_results, axis=0, ignore_index=True)
        all_summary_results_df.to_csv(
            os.path.join(RUN_DIR, "all_summary_metrics.csv"),
            index=False
        )

        print("\n当前已完成数据集汇总结果：")
        print(all_summary_results_df)


if __name__ == "__main__":
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    logger = TeeLogger(LOG_PATH)
    sys.stdout = logger
    sys.stderr = logger

    start_time = time.time()

    try:
        print("=" * 90)
        print("RealMLP 实验开始")
        print(f"开始时间: {datetime.now()}")
        print(f"运行目录: {RUN_DIR}")
        print("=" * 90)

        save_experiment_config()

        for dataset_name, data_path in DATA_FILES.items():
            run_one_dataset(dataset_name, data_path)
            merge_all_results()

        end_time = time.time()

        print("\n全部可用结果已合并完成。")
        print(f"结束时间: {datetime.now()}")
        print(f"总运行时间: {(end_time - start_time) / 60:.2f} 分钟")
        print("=" * 90)

        print(f"实验完成。日志保存在: {LOG_PATH}")
        print(f"配置保存在: {CONFIG_PATH}")
        print(f"结果目录: {RUN_DIR}")

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        logger.close()