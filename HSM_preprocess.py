import os
import pandas as pd
import numpy as np
# =========================================================
# 1. 基础工具函数
# =========================================================
def sigmoid(x):
    """Sigmoid（逻辑函数）：把实数映射到 0~1 概率"""
    return 1 / (1 + np.exp(-x))
def safe_cols(df, cols):
    """只保留数据中真实存在的列"""
    return [c for c in cols if c in df.columns]
def standardize(series):
    """标准化：用于构造风险分数"""
    median = series.median()
    std = series.std()
    if pd.isna(std) or std == 0:
        std = 1.0
    return (series.fillna(median) - median) / std
# =========================================================
# 2. 定义变量组
#    这里按“检查面板（panel，检查组）”来做整组缺失
#    你可以按自己的列名继续补充
# =========================================================
def get_feature_groups(df):

    groups = {

        # 基础生命体征
        "基础生命体征": [
            "hr",
            "sbp",
            "dbp",
            "map",
            "resp_rate",
            "spo2",
            "temp"
        ],

        # GCS评分
        "GCS评分": [
            "gcs_eye",
            "gcs_verbal",
            "gcs_motor"
        ],

        # 呼吸机参数
        "呼吸机参数": [
            "fio2",
            "peep"
        ],

        # 血常规
        "血常规": [
            "wbc",
            "hemoglobin",
            "hematocrit",
            "platelets",
            "rdw"
        ],

        # 电解质与肾功能
        "电解质与肾功能": [
            "sodium",
            "potassium",
            "chloride",
            "bicarbonate",
            "bun",
            "creatinine",
            "glucose",
            "magnesium"
        ],

        # 肾功能复查（重叠组）
        "肾功能复查": [
            "bun",
            "creatinine"
        ],

        # 血糖单查（重叠组）
        "血糖单查": [
            "glucose"
        ],

        # 血气分析
        "血气分析": [
            "ph",
            "po2",
            "pco2",
            "base_excess",
            "lactate"
        ],

        # 乳酸单查（重叠组）
        "乳酸单查": [
            "lactate"
        ],

        # 肝功能
        "肝功能": [
            "alt",
            "ast",
            "alp"
        ],

        # 凝血功能
        "凝血功能": [
            "pt",
            "inr",
            "ptt"
        ],

        # 尿量监测
        "尿量监测": [
            "urine_output"
        ],

        # 生命体征波动
        "生命体征波动": [
            "hr_std",
            "map_std"
        ]
    }

    groups = {k: safe_cols(df, v) for k, v in groups.items()}
    groups = {k: v for k, v in groups.items() if len(v) > 0}

    return groups
# =========================================================
# 3. 构造病情风险分数
#    风险越高 -> 越可能做更多检查 -> 越不容易缺失
# =========================================================
def build_risk_score(df):
    score = np.zeros(len(df), dtype=float)
    if "age" in df.columns:
        score += 0.4 * standardize(df["age"])
    if "hr" in df.columns:
        score += 0.6 * np.abs(standardize(df["hr"]))
    if "map" in df.columns:
        map_filled = df["map"].fillna(df["map"].median())
        score += 0.8 * (map_filled < 65).astype(float)
    if "resp_rate" in df.columns:
        score += 0.5 * np.abs(standardize(df["resp_rate"]))
    if "spo2" in df.columns:
        spo2_filled = df["spo2"].fillna(df["spo2"].median())
        score += 0.8 * (spo2_filled < 92).astype(float)
    if "temp" in df.columns:
        score += 0.4 * np.abs(standardize(df["temp"]))
    if "lactate" in df.columns:
        lactate_filled = df["lactate"].fillna(df["lactate"].median())
        score += 0.7 * (lactate_filled > 2.0).astype(float)
    if "creatinine" in df.columns:
        cre_filled = df["creatinine"].fillna(df["creatinine"].median())
        score += 0.5 * (cre_filled > cre_filled.median()).astype(float)
    return score
# =========================================================
# 4. 病人级缺失倾向
#    模拟：有些病人整体数据更完整，有些更稀疏
# =========================================================
def build_patient_missing_propensity(df, risk_score, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.7, len(df))
    propensity = -0.8 * risk_score + noise
    return propensity
# =========================================================
# 5. 计算总缺失率
# =========================================================
def total_missing_rate(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = []
    use_cols = [c for c in df.columns if c not in exclude_cols]
    return df[use_cols].isna().mean().mean()
# =========================================================
# 7. 单轮“临床流程级缺失”注入
#    - 整组缺失
#    - 再加少量组内单项缺失
# =========================================================
def inject_group_missing_once(
    df,
    groups,
    base_strength,
    seed=42
):
    rng = np.random.default_rng(seed)
    df_sim = df.copy()

    risk_score = build_risk_score(df_sim)
    patient_propensity = build_patient_missing_propensity(df_sim, risk_score, seed=seed)
    for i, (group_name, cols) in enumerate(groups.items(), start=1):
        if len(cols) == 0:
            continue
        adjusted_strength = base_strength
        # 缺失打分：越高越容易整组缺失
        missing_logit = adjusted_strength + 1.0 * patient_propensity - 0.9 * risk_score
        miss_prob = sigmoid(missing_logit)
        group_drop = rng.random(len(df_sim)) < miss_prob
        # 整组缺失
        for col in cols:
            mask = group_drop & df_sim[col].notna()
            df_sim.loc[mask, col] = np.nan
    return df_sim
# =========================================================
# 8. 逐步逼近目标总缺失率
# =========================================================
def simulate_to_target_missing_rate(
    df,
    target_missing_rate,
    exclude_cols=None,
    seed=42,
    max_iter=60,
    verbose=True
):
    """
    逐步增加“检查组级缺失”，直到接近目标总缺失率
    """
    if exclude_cols is None:
        exclude_cols = ["stay_id", "subject_id", "hadm_id", "label"]
    groups = get_feature_groups(df)
    df_sim = df.copy()
    current_rate = total_missing_rate(df_sim, exclude_cols=exclude_cols)
    if verbose:
        print("=" * 70)
        print(f"Start target missing rate = {target_missing_rate:.0%}")
        print(f"Original total missing rate = {current_rate:.4f}")
        print("=" * 70)
    if current_rate >= target_missing_rate:
        if verbose:
            print("Original missing rate is already >= target. Return original data.")
        return df_sim
    for step in range(max_iter):
        gap = target_missing_rate - current_rate
        if gap <= 0.002:
            break
        # 根据还差多少，动态调整强度
        if gap > 0.30:
            base_strength = 1.8
        elif gap > 0.22:
            base_strength = 1.2
        elif gap > 0.16:
            base_strength = 0.8
        elif gap > 0.10:
            base_strength = 0.45
        elif gap > 0.05:
            base_strength = 0.18
        elif gap > 0.02:
            base_strength = -0.05
        else:
            base_strength = -0.35
        df_candidate = inject_group_missing_once(
            df=df_sim,
            groups=groups,
            base_strength=base_strength,
            seed=seed + step
        )
        new_rate = total_missing_rate(df_candidate, exclude_cols=exclude_cols)
        if verbose:
            print(
                f"Iter {step + 1:02d}: current={current_rate:.4f}, "
                f"candidate={new_rate:.4f}, gap={gap:.4f}"
            )
        # 如果超过目标太多，就降强度再试一次
        if new_rate > target_missing_rate + 0.02:
            df_candidate = inject_group_missing_once(
                df=df_sim,
                groups=groups,
                base_strength=base_strength * 0.55,
                seed=seed + 1000 + step
            )
            new_rate = total_missing_rate(df_candidate, exclude_cols=exclude_cols)

            if verbose:
                print(f"          reduced -> candidate={new_rate:.4f}")
        df_sim = df_candidate
        current_rate = new_rate
        if current_rate >= target_missing_rate - 0.002:
            break
    if verbose:
        print(f"Final total missing rate = {current_rate:.4f}")
    return df_sim
# =========================================================
# 9. 生成列级缺失报告
# =========================================================
def build_missing_report(df_before, df_after, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = ["stay_id", "subject_id", "hadm_id", "label"]
    use_cols = [c for c in df_before.columns if c not in exclude_cols]
    report = pd.DataFrame({
        "column": use_cols,
        "missing_before": df_before[use_cols].isna().mean().values,
        "missing_after": df_after[use_cols].isna().mean().values
    })
    report["missing_added"] = report["missing_after"] - report["missing_before"]
    report = report.sort_values("missing_added", ascending=False).reset_index(drop=True)
    return report
# =========================================================
# 10. 主程序
# =========================================================
if __name__ == "__main__":
    input_path = "/root/autodl-fs/Tab/cleaned_mimic_4h_for_ml.csv"
    output_dir =  "/root/autodl-fs/Tab/clinical_missing_outputs_no_label_panel_only"
    os.makedirs(output_dir, exist_ok=True)
    # 这里会一路生成到 90%
    target_rates = [0.50, 0.60, 0.70, 0.80, 0.90]
    exclude_cols = ["stay_id", "subject_id", "hadm_id", "label"]
    df = pd.read_csv(input_path)
    print("Input file:", input_path)
    print("Data shape:", df.shape)
    print("Original total missing rate:", round(total_missing_rate(df, exclude_cols), 4))
    for target_rate in target_rates:
        df_sim = simulate_to_target_missing_rate(
            df=df,
            target_missing_rate=target_rate,
            exclude_cols=exclude_cols,
            seed=42,
            max_iter=60,
            verbose=True
        )
        final_rate = total_missing_rate(df_sim, exclude_cols=exclude_cols)
        report = build_missing_report(df, df_sim, exclude_cols=exclude_cols)
        pct = int(target_rate * 100)
        output_data_path = os.path.join(output_dir, f"simulated_missing_rate_{pct}.csv")
        output_report_path = os.path.join(output_dir, f"missing_report_{pct}.csv")
        df_sim.to_csv(output_data_path, index=False)
        report.to_csv(output_report_path, index=False)
        print("-" * 70)
        print("Saved data file:", output_data_path)
        print("Saved report file:", output_report_path)
        print("Final total missing rate:", round(final_rate, 4))
        print("-" * 70)