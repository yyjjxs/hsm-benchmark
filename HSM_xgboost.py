import os
# 先控制线程，避免环境报错
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    brier_score_loss
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)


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

OUTPUT_DIR = "/root/autodl-fs/Tab/xg_cat_ex_cate"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SPLITS = 10
RANDOM_STATE = 42
MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 200


# =========================================================
# 2. 评估函数
# =========================================================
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


# =========================================================
# 3. 单个数据文件的训练与评估
#    只在“该数据集全部跑完后”输出一次
# =========================================================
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

    drop_cols = ["stay_id", "subject_id", "hadm_id", "label", "icu_intime", "time_boundary"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y = df["label"].copy()

    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if len(non_numeric_cols) > 0:
        raise ValueError(f"{dataset_name} 存在非数值列，需先处理: {non_numeric_cols}")

    miss_rate = total_missing_rate(
        df,
        exclude_cols=["stay_id", "subject_id", "hadm_id", "label", "icu_intime", "time_boundary"]
    )

    print(f"样本数: {len(df)}")
    print(f"特征数: {X.shape[1]}")
    print(f"正样本比例: {y.mean():.4f}")
    print(f"总缺失率: {miss_rate:.4f}")

    oof_results = pd.DataFrame({
        "true_label": y.values,
        "fold": np.zeros(len(y), dtype=int),
        "prob_xgb": np.nan,
        "prob_catboost": np.nan
    })

    fold_records = []

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train_full = X.iloc[train_idx].copy()
        y_train_full = y.iloc[train_idx].copy()

        X_test = X.iloc[test_idx].copy()
        y_test = y.iloc[test_idx].copy()

        X_train, X_valid, y_train, y_valid = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.15,
            stratify=y_train_full,
            random_state=RANDOM_STATE
        )

        oof_results.loc[test_idx, "fold"] = fold

        

        # -------------------------------------------------
        # XGBoost（极端梯度提升）
        # 早停参数直接放进构造器，兼容性通常更稳
        # -------------------------------------------------
        xgb = XGBClassifier(
            n_estimators=MAX_ROUNDS,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=8,
            missing=np.nan,
            tree_method="hist",
            device="cuda",
            early_stopping_rounds=EARLY_STOPPING_ROUNDS
        )

        xgb.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            verbose=False
        )

        xgb_prob = xgb.predict_proba(X_test)[:, 1]
        oof_results.loc[test_idx, "prob_xgb"] = xgb_prob
        xgb_metrics = evaluate_metrics(y_test, xgb_prob)

        # 尽量稳地读取最佳轮次
        xgb_best_iteration = None
        if hasattr(xgb, "best_iteration") and xgb.best_iteration is not None:
            xgb_best_iteration = xgb.best_iteration
        else:
            try:
                booster = xgb.get_booster()
                if hasattr(booster, "best_iteration"):
                    xgb_best_iteration = booster.best_iteration
            except Exception:
                pass

        # -------------------------------------------------
        # CatBoost（类别提升）
        # GPU 上用 Logloss（对数损失）做早停更稳
        # -------------------------------------------------
        cat = CatBoostClassifier(
            iterations=MAX_ROUNDS,
            learning_rate=0.03,
            depth=6,
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=RANDOM_STATE,
            verbose=False,
            task_type="GPU",
            devices="0"
        )

        cat.fit(
            X_train,
            y_train,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False
        )

        cat_prob = cat.predict_proba(X_test)[:, 1]
        oof_results.loc[test_idx, "prob_catboost"] = cat_prob
        cat_metrics = evaluate_metrics(y_test, cat_prob)

        cat_best_iteration = cat.get_best_iteration()

        fold_records.append({
            "dataset": dataset_name,
            "fold": fold,
            "missing_rate": miss_rate,

            "xgb_best_iteration": xgb_best_iteration,
            "xgb_Accuracy": xgb_metrics["Accuracy"],
            "xgb_ROC_AUC": xgb_metrics["ROC_AUC"],
            "xgb_PR_AUC": xgb_metrics["PR_AUC"],
            "xgb_Brier": xgb_metrics["Brier"],

            "cat_best_iteration": cat_best_iteration,
            "cat_Accuracy": cat_metrics["Accuracy"],
            "cat_ROC_AUC": cat_metrics["ROC_AUC"],
            "cat_PR_AUC": cat_metrics["PR_AUC"],
            "cat_Brier": cat_metrics["Brier"]
        })

    # =====================================================
    # 该数据集全部跑完后，再统一汇总输出一次
    # =====================================================
    xgb_final_metrics = evaluate_metrics(oof_results["true_label"], oof_results["prob_xgb"])
    cat_final_metrics = evaluate_metrics(oof_results["true_label"], oof_results["prob_catboost"])

    fold_df = pd.DataFrame(fold_records)

    xgb_best_iter_mean = fold_df["xgb_best_iteration"].dropna().mean() if fold_df["xgb_best_iteration"].notna().any() else np.nan
    cat_best_iter_mean = fold_df["cat_best_iteration"].dropna().mean() if fold_df["cat_best_iteration"].notna().any() else np.nan

    summary_df = pd.DataFrame([
        {
            "dataset": dataset_name,
            "missing_rate": miss_rate,
            "model": "XGBoost",
            "best_iteration_mean": xgb_best_iter_mean,
            "Accuracy": xgb_final_metrics["Accuracy"],
            "ROC_AUC": xgb_final_metrics["ROC_AUC"],
            "PR_AUC": xgb_final_metrics["PR_AUC"],
            "Brier": xgb_final_metrics["Brier"]
        },
        {
            "dataset": dataset_name,
            "missing_rate": miss_rate,
            "model": "CatBoost",
            "best_iteration_mean": cat_best_iter_mean,
            "Accuracy": cat_final_metrics["Accuracy"],
            "ROC_AUC": cat_final_metrics["ROC_AUC"],
            "PR_AUC": cat_final_metrics["PR_AUC"],
            "Brier": cat_final_metrics["Brier"]
        }
    ])

    print("\n该缺失率文件最终结果：")
    print(summary_df)

    if np.isnan(xgb_best_iter_mean):
        print("XGBoost 未读取到最佳轮次，说明当前环境下早停可能没有真正生效。")
    else:
        print(f"XGBoost 平均最佳轮次: {xgb_best_iter_mean:.2f} / {MAX_ROUNDS}")

    if np.isnan(cat_best_iter_mean):
        print("CatBoost 未读取到最佳轮次。")
    else:
        print(f"CatBoost 平均最佳轮次: {cat_best_iter_mean:.2f} / {MAX_ROUNDS}")

    # 保存文件
    oof_path = os.path.join(OUTPUT_DIR, f"oof_{dataset_name}.csv")
    fold_path = os.path.join(OUTPUT_DIR, f"fold_metrics_{dataset_name}.csv")
    summary_path = os.path.join(OUTPUT_DIR, f"summary_{dataset_name}.csv")

    oof_results.to_csv(oof_path, index=False)
    fold_df.to_csv(fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    return oof_results, fold_df, summary_df


# =========================================================
# 4. 主程序：批量跑所有缺失程度
# =========================================================
if __name__ == "__main__":
    all_fold_results = []
    all_summary_results = []

    for dataset_name, data_path in DATA_FILES.items():
        oof_df, fold_df, summary_df = run_one_dataset(dataset_name, data_path)

        if fold_df is not None:
            all_fold_results.append(fold_df)
        if summary_df is not None:
            all_summary_results.append(summary_df)

    if len(all_fold_results) > 0:
        all_fold_results_df = pd.concat(all_fold_results, axis=0, ignore_index=True)
        all_fold_results_path = os.path.join(OUTPUT_DIR, "all_fold_metrics.csv")
        all_fold_results_df.to_csv(all_fold_results_path, index=False)
        print("\n已保存所有数据集的每折结果：")
        print(all_fold_results_path)

    if len(all_summary_results) > 0:
        all_summary_results_df = pd.concat(all_summary_results, axis=0, ignore_index=True)
        all_summary_results_path = os.path.join(OUTPUT_DIR, "all_summary_metrics.csv")
        all_summary_results_df.to_csv(all_summary_results_path, index=False)
        print("\n已保存所有数据集的汇总结果：")
        print(all_summary_results_path)

        print("\n所有数据集汇总结果：")
        print(all_summary_results_df)