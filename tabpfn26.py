import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

# 如果需要 Hugging Face 镜像，取消下一行注释
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import gc
import json
import time
import sys
import warnings
import platform
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    brier_score_loss
)

from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)


# =========================================================
# 0. 日志工具
# =========================================================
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


# =========================================================
# 1. 路径设置
# =========================================================
DATA_FILES = {
    "original": "/root/autodl-fs/Tab/cleaned_mimic_4h_for_ml.csv",
    "missing_50": "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only/simulated_missing_rate_50.csv",
    "missing_60": "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only/simulated_missing_rate_60.csv",
    "missing_70": "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only/simulated_missing_rate_70.csv",
    "missing_80": "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only/simulated_missing_rate_80.csv",
    "missing_90": "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only/simulated_missing_rate_90.csv"
}

# 你需要把 TabPFN 2.6 权重下载到这个路径
# Hugging Face: Prior-Labs/tabpfn_2_6
MODEL_PATH = "/root/autodl-fs/Tab/tabpfn_2_6/tabpfn-v2.6-classifier-v2.6_default.ckpt"

BASE_OUTPUT_DIR = "/root/autodl-fs/Tab/tabpfn26_compare_across_missing_no_label_panel_only"
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

N_SPLITS = 10
RANDOM_STATE = 42
MAX_CONTEXT_ROWS = 50000
PRED_BATCH_SIZE = 1000

EXPERIMENT_NAME = "tabpfn26_missing_benchmark"
RUN_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = os.path.join(BASE_OUTPUT_DIR, f"{EXPERIMENT_NAME}_{RUN_TIME}")
os.makedirs(RUN_DIR, exist_ok=True)

LOG_PATH = os.path.join(RUN_DIR, "run.log")
CONFIG_PATH = os.path.join(RUN_DIR, "config.json")


# =========================================================
# 2. 工具函数
# =========================================================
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
        "model_path": MODEL_PATH,
        "base_output_dir": BASE_OUTPUT_DIR,
        "run_dir": RUN_DIR,
        "model": "TabPFN-2.6",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "max_context_rows": MAX_CONTEXT_ROWS,
        "prediction_batch_size": PRED_BATCH_SIZE,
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


def create_tabpfn26_model():
    """
    这里优先使用本地 TabPFN 2.6 权重。
    如果你的 tabpfn 版本不支持 model_path 参数，会自动回退到默认构造方式。
    """
    if not os.path.exists(MODEL_PATH):
        print(f"[警告] 未找到本地 TabPFN 2.6 权重: {MODEL_PATH}")
        print("如果希望离线运行，请先下载 Prior-Labs/tabpfn_2_6 权重到该路径。")

    try:
        return TabPFNClassifier(
            device="cuda" if torch.cuda.is_available() else "cpu",
            model_path=MODEL_PATH
        )
    except TypeError:
        return TabPFNClassifier(
            device="cuda" if torch.cuda.is_available() else "cpu"
        )


def safe_predict_proba(model, X_test):
    probs = []

    for i in range(0, len(X_test), PRED_BATCH_SIZE):
        X_batch = X_test[i:i + PRED_BATCH_SIZE]
        batch_probs = model.predict_proba(X_batch)[:, 1]
        probs.extend(batch_probs)

    return np.asarray(probs)


def is_dataset_finished(dataset_name):
    summary_path = os.path.join(RUN_DIR, f"summary_{dataset_name}.csv")
    fold_path = os.path.join(RUN_DIR, f"fold_metrics_{dataset_name}.csv")
    oof_path = os.path.join(RUN_DIR, f"oof_{dataset_name}.csv")

    if not (
        os.path.exists(summary_path)
        and os.path.exists(fold_path)
        and os.path.exists(oof_path)
    ):
        return False

    try:
        summary_df = pd.read_csv(summary_path)
        fold_df = pd.read_csv(fold_path)
        oof_df = pd.read_csv(oof_path)

        if len(summary_df) != 1:
            return False
        if summary_df["dataset"].iloc[0] != dataset_name:
            return False
        if len(fold_df) != N_SPLITS:
            return False
        if oof_df["prob_tabpfn26"].isna().any():
            return False

        return True
    except Exception:
        return False


# =========================================================
# 3. 单个数据集运行
# =========================================================
def run_one_dataset(dataset_name, data_path, force_rerun=False):
    summary_path = os.path.join(RUN_DIR, f"summary_{dataset_name}.csv")
    fold_path = os.path.join(RUN_DIR, f"fold_metrics_{dataset_name}.csv")
    oof_path = os.path.join(RUN_DIR, f"oof_{dataset_name}.csv")

    if (not force_rerun) and is_dataset_finished(dataset_name):
        print(f"[跳过] {dataset_name} 已完成")
        return (
            pd.read_csv(oof_path),
            pd.read_csv(fold_path),
            pd.read_csv(summary_path)
        )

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

    X = X_df.values.astype(np.float32)
    y = y.values.astype(int)

    miss_rate = total_missing_rate(df, exclude_cols=drop_cols)

    print(f"样本数: {len(df)}")
    print(f"特征数: {X.shape[1]}")
    print(f"正样本比例: {y.mean():.4f}")
    print(f"总缺失率: {miss_rate:.4f}")

    oof_results = pd.DataFrame({
        "true_label": y,
        "fold": np.zeros(len(y), dtype=int),
        "prob_tabpfn26": np.nan
    })

    fold_records = []

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"  Fold {fold}/{N_SPLITS}")

        X_train_full = X[train_idx]
        y_train_full = y[train_idx]

        X_test = X[test_idx]
        y_test = y[test_idx]

        oof_results.loc[test_idx, "fold"] = fold

        # 和 Real-TabPFN 2.5 保持一致：最多使用 50000 条上下文样本
        if len(train_idx) > MAX_CONTEXT_ROWS:
            sss = StratifiedShuffleSplit(
                n_splits=1,
                train_size=MAX_CONTEXT_ROWS,
                random_state=RANDOM_STATE
            )
            sub_idx, _ = next(sss.split(X_train_full, y_train_full))
            X_train = X_train_full[sub_idx]
            y_train = y_train_full[sub_idx]
        else:
            X_train = X_train_full
            y_train = y_train_full

        model = create_tabpfn26_model()

        model.fit(X_train, y_train)

        fold_probs = safe_predict_proba(model, X_test)

        if np.isnan(fold_probs).any():
            raise ValueError(f"{dataset_name} Fold {fold} 出现 NaN 预测")

        oof_results.loc[test_idx, "prob_tabpfn26"] = fold_probs

        fold_metrics = evaluate_metrics(y_test, fold_probs)

        fold_records.append({
            "dataset": dataset_name,
            "fold": fold,
            "missing_rate": miss_rate,
            "Accuracy": fold_metrics["Accuracy"],
            "ROC_AUC": fold_metrics["ROC_AUC"],
            "PR_AUC": fold_metrics["PR_AUC"],
            "Brier": fold_metrics["Brier"],
            "train_context_rows": len(X_train)
        })

        del model
        gc.collect()
        torch.cuda.empty_cache()

    final_metrics = evaluate_metrics(
        oof_results["true_label"].values,
        oof_results["prob_tabpfn26"].values
    )

    fold_df = pd.DataFrame(fold_records)

    summary_df = pd.DataFrame([{
        "dataset": dataset_name,
        "missing_rate": miss_rate,
        "model": "TabPFN-2.6",
        "Accuracy": final_metrics["Accuracy"],
        "ROC_AUC": final_metrics["ROC_AUC"],
        "PR_AUC": final_metrics["PR_AUC"],
        "Brier": final_metrics["Brier"],
        "mean_train_context_rows": fold_df["train_context_rows"].mean()
    }])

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


# =========================================================
# 4. 主程序
# =========================================================
if __name__ == "__main__":
    FORCE_RERUN = False

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    logger = TeeLogger(LOG_PATH)
    sys.stdout = logger
    sys.stderr = logger

    start_time = time.time()

    try:
        print("=" * 90)
        print("TabPFN-2.6 实验开始")
        print(f"开始时间: {datetime.now()}")
        print(f"运行目录: {RUN_DIR}")
        print(f"MODEL_PATH: {MODEL_PATH}")
        print(f"MAX_CONTEXT_ROWS: {MAX_CONTEXT_ROWS}")
        print(f"Prediction batch size: {PRED_BATCH_SIZE}")
        print("=" * 90)

        save_experiment_config()

        for dataset_name, data_path in DATA_FILES.items():
            run_one_dataset(
                dataset_name=dataset_name,
                data_path=data_path,
                force_rerun=FORCE_RERUN
            )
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