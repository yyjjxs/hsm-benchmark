# ============================================================
# Causilo benchmark for MIMIC-IV structured missingness study
#
# Protocol:
#   - 6 missingness scenarios
#   - 10-fold StratifiedKFold
#   - SAME folds across all scenarios
#   - Full outer-training fold as training/context
#   - Test fold never enters fit/context
#   - Preserve NaN; NO external imputation
#   - NO external query batching
#   - Metrics:
#       Accuracy
#       ROC-AUC
#       PR-AUC
#       Brier score
#   - Save:
#       environment
#       split manifest
#       fold metrics
#       per-dataset OOF predictions
#       pooled OOF summary
#
# Smoke test:
#   TEST_MODE = True
#       -> original dataset, Fold 1 only
#
# Formal benchmark:
#   TEST_MODE = False
#       -> all 6 datasets x 10 folds
# ============================================================

import os
import sys
import gc
import json
import time
import platform
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import torch

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from causilo import CausiloClassifier


# ============================================================
# 1. CONFIG
# ============================================================

SEED = 42
N_SPLITS = 10

# ------------------------------------------------------------
# First run:
#   True  -> original, Fold 1 only
#
# After smoke test succeeds:
#   False -> all 6 datasets x 10 folds
# ------------------------------------------------------------
TEST_MODE = False


DATASETS = {
    "original":
        "/root/autodl-fs/Tab/cleaned_mimic_4h_for_ml.csv",

    "missing_50":
        "/root/autodl-fs/Tab/"
        "clinical_missing_outputs_no_label_panel_only/"
        "simulated_missing_rate_50.csv",

    "missing_60":
        "/root/autodl-fs/Tab/"
        "clinical_missing_outputs_no_label_panel_only/"
        "simulated_missing_rate_60.csv",

    "missing_70":
        "/root/autodl-fs/Tab/"
        "clinical_missing_outputs_no_label_panel_only/"
        "simulated_missing_rate_70.csv",

    "missing_80":
        "/root/autodl-fs/Tab/"
        "clinical_missing_outputs_no_label_panel_only/"
        "simulated_missing_rate_80.csv",

    "missing_90":
        "/root/autodl-fs/Tab/"
        "clinical_missing_outputs_no_label_panel_only/"
        "simulated_missing_rate_90.csv",
}


LABEL_COL = "label"

ID_COLS = [
    "subject_id",
    "hadm_id",
    "stay_id",
]

DROP_COLS = ID_COLS + [
    LABEL_COL,
    "icu_intime",
    "time_boundary",
]


OUTPUT_ROOT = Path(
    "/root/autodl-fs/Tab/causilo_missingness_benchmark"
)


# ------------------------------------------------------------
# Causilo configuration
#
# Official default benchmark configuration:
#   n_estimators = 8
#   random_state = 42
#
# use_kv_cache=False:
#   keep official default;
#   each outer fold only needs one full test-fold prediction.
#
# retain_preprocessing=True:
#   official default.
# ------------------------------------------------------------
CAUSILO_N_ESTIMATORS = 8
CAUSILO_DEVICE = "cuda:0"
CAUSILO_USE_KV_CACHE = False
CAUSILO_RETAIN_PREPROCESSING = True


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 3. ENVIRONMENT INFO
# ============================================================

def get_package_version(package_name):
    try:
        from importlib.metadata import version
        return version(package_name)
    except Exception:
        return "unknown"


def print_environment():
    print("Python:", sys.version.replace("\n", " "))
    print("Causilo:", get_package_version("causilo"))
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        total_mem = torch.cuda.get_device_properties(0).total_memory
        print(
            f"GPU total memory: "
            f"{total_mem / 1024**3:.2f} GiB"
        )
    else:
        print("GPU: None")


def environment_dict():
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "causilo": get_package_version("causilo"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": get_package_version("scikit-learn"),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_total_memory_GiB"] = (
            props.total_memory / 1024**3
        )

    return env


# ============================================================
# 4. DATA LOADING
# ============================================================

def load_dataset(path):
    df = pd.read_csv(path)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COL}' not found:\n{path}"
        )

    return df


def get_feature_columns(df):
    return [
        col
        for col in df.columns
        if col not in DROP_COLS
    ]


def dataframe_to_xy(df, feature_cols):
    """
    Keep NaN values intact.
    No imputation.
    No missing indicators added.
    """

    X_df = df[feature_cols].copy()

    # Our current MIMIC benchmark uses numeric/binary features.
    # Fail loudly rather than silently changing preprocessing.
    non_numeric = [
        c for c in feature_cols
        if not pd.api.types.is_numeric_dtype(X_df[c])
    ]

    if non_numeric:
        raise TypeError(
            "Non-numeric feature columns detected. "
            "Do not silently encode them because that would change "
            "the benchmark preprocessing.\n"
            f"Columns: {non_numeric}"
        )

    X = X_df.to_numpy(
        dtype=np.float32,
        copy=True,
    )

    y = df[LABEL_COL].to_numpy(dtype=np.int64)

    return X, y


# ============================================================
# 5. DATASET ALIGNMENT CHECKS
# ============================================================

def check_all_datasets():
    print("Checking all six datasets...")

    reference_df = load_dataset(DATASETS["original"])
    reference_features = get_feature_columns(reference_df)

    reference_y = reference_df[LABEL_COL].to_numpy()
    reference_n = len(reference_df)

    reference_id_cols = [
        col
        for col in ID_COLS
        if col in reference_df.columns
    ]

    for name, path in DATASETS.items():

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name}: file does not exist:\n{path}"
            )

        df = load_dataset(path)

        # ----------------------------------------------------
        # Row count
        # ----------------------------------------------------
        if len(df) != reference_n:
            raise ValueError(
                f"{name}: row count mismatch "
                f"{len(df)} != {reference_n}"
            )

        # ----------------------------------------------------
        # Label sequence
        # ----------------------------------------------------
        y = df[LABEL_COL].to_numpy()

        if not np.array_equal(y, reference_y):
            raise ValueError(
                f"{name}: label sequence differs from original."
            )

        # ----------------------------------------------------
        # Feature columns
        # ----------------------------------------------------
        features = get_feature_columns(df)

        if features != reference_features:
            raise ValueError(
                f"{name}: feature columns/order differ "
                f"from original."
            )

        # ----------------------------------------------------
        # ID alignment where IDs are actually present
        # ----------------------------------------------------
        checked_ids = []

        for col in reference_id_cols:

            if col not in df.columns:
                raise ValueError(
                    f"{name}: reference has ID column "
                    f"'{col}' but this dataset does not."
                )

            ref_values = reference_df[col].to_numpy()
            cur_values = df[col].to_numpy()

            # Handles normal non-null ID columns.
            if not np.array_equal(
                ref_values,
                cur_values,
                equal_nan=True,
            ):
                raise ValueError(
                    f"{name}: ID column '{col}' "
                    f"is not aligned with original."
                )

            checked_ids.append(col)

        print(
            f"  {name}: row count, label sequence, "
            f"feature columns OK; "
            f"ID columns checked: {checked_ids}"
        )

    if len(reference_id_cols) == 0:
        print(
            "NOTE: no ID columns. These checks do NOT prove "
            "row identity. Cross-scene matching assumes that "
            "missingness generation preserved the original "
            "row order. row_index is only the CSV row position."
        )

    return (
        reference_df,
        reference_features,
        reference_y,
    )


# ============================================================
# 6. COMMON FOLDS
# ============================================================

def build_common_folds(y):
    """
    Generate the outer CV split ONCE from the original labels.

    All six missingness scenarios reuse exactly these indices.
    """

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    folds = []

    dummy_X = np.zeros(
        (len(y), 1),
        dtype=np.uint8,
    )

    for fold_idx, (train_idx, test_idx) in enumerate(
        skf.split(dummy_X, y),
        start=1,
    ):
        folds.append(
            {
                "fold": fold_idx,
                "train_idx": train_idx,
                "test_idx": test_idx,
            }
        )

    return folds


def save_split_manifest(
    reference_df,
    folds,
    output_dir,
):
    fold_assignment = np.zeros(
        len(reference_df),
        dtype=np.int16,
    )

    for split in folds:
        fold_assignment[
            split["test_idx"]
        ] = split["fold"]

    manifest = pd.DataFrame(
        {
            "row_index": np.arange(
                len(reference_df),
                dtype=np.int64,
            ),
            "fold": fold_assignment,
            LABEL_COL:
                reference_df[LABEL_COL].to_numpy(),
        }
    )

    for col in ID_COLS:
        if col in reference_df.columns:
            manifest[col] = reference_df[col].to_numpy()

    manifest.to_csv(
        output_dir / "split_manifest.csv",
        index=False,
    )


# ============================================================
# 7. METRICS
# ============================================================

def calculate_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(np.int64)

    return {
        "Accuracy":
            float(
                accuracy_score(
                    y_true,
                    pred,
                )
            ),

        "ROC_AUC":
            float(
                roc_auc_score(
                    y_true,
                    prob,
                )
            ),

        "PR_AUC":
            float(
                average_precision_score(
                    y_true,
                    prob,
                )
            ),

        "Brier":
            float(
                brier_score_loss(
                    y_true,
                    prob,
                )
            ),
    }


# ============================================================
# 8. GPU MEMORY
# ============================================================

def reset_gpu_memory_stats():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def get_gpu_memory_stats():
    if not torch.cuda.is_available():
        return {
            "peak_allocated_GiB": np.nan,
            "peak_reserved_GiB": np.nan,
        }

    torch.cuda.synchronize()

    return {
        "peak_allocated_GiB":
            float(
                torch.cuda.max_memory_allocated()
                / 1024**3
            ),

        "peak_reserved_GiB":
            float(
                torch.cuda.max_memory_reserved()
                / 1024**3
            ),
    }


# ============================================================
# 9. MODEL CREATION
# ============================================================

def create_model():
    return CausiloClassifier(
        n_estimators=CAUSILO_N_ESTIMATORS,
        random_state=SEED,
        device=CAUSILO_DEVICE,
        use_kv_cache=CAUSILO_USE_KV_CACHE,
        retain_preprocessing=(
            CAUSILO_RETAIN_PREPROCESSING
        ),
    )


# ============================================================
# 10. POSITIVE-CLASS PROBABILITY
# ============================================================

def extract_positive_probability(model, proba):
    """
    Do not blindly assume column 1.
    Explicitly locate class label 1.
    """

    proba = np.asarray(proba)

    if proba.ndim != 2:
        raise ValueError(
            f"predict_proba returned shape {proba.shape}"
        )

    classes = np.asarray(model.classes_)

    positive_locations = np.where(classes == 1)[0]

    if len(positive_locations) != 1:
        raise ValueError(
            "Could not uniquely identify positive class 1. "
            f"classes_={classes}"
        )

    positive_idx = positive_locations[0]

    prob = proba[:, positive_idx]

    if not np.all(np.isfinite(prob)):
        raise ValueError(
            "Non-finite probabilities detected."
        )

    if np.any(prob < 0) or np.any(prob > 1):
        raise ValueError(
            "Probability outside [0, 1]."
        )

    return prob.astype(np.float64)


# ============================================================
# 11. ONE FOLD
# ============================================================

def run_one_fold(
    dataset_name,
    X,
    y,
    train_idx,
    test_idx,
    fold_number,
):
    fold_start = time.perf_counter()

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]

    print()
    print(f"Fold {fold_number}/{N_SPLITS}")

    print(
        f"Outer train: {len(train_idx):,}"
    )

    print(
        f"Train/context: {len(X_train):,}"
    )

    print(
        f"Test: {len(X_test):,}"
    )

    print(
        "Train positive rate: "
        f"{y_train.mean():.6f}"
    )

    print(
        "Test positive rate: "
        f"{y_test.mean():.6f}"
    )

    print(
        "Train missing rate: "
        f"{np.isnan(X_train).mean():.6f}"
    )

    print(
        "Test missing rate: "
        f"{np.isnan(X_test).mean():.6f}"
    )

    # --------------------------------------------------------
    # GPU peak memory should cover model creation + fit +
    # prediction.
    # --------------------------------------------------------
    reset_gpu_memory_stats()

    # --------------------------------------------------------
    # Model creation
    # --------------------------------------------------------
    create_start = time.perf_counter()

    model = create_model()

    model_create_seconds = (
        time.perf_counter() - create_start
    )

    # --------------------------------------------------------
    # FIT
    # --------------------------------------------------------
    print()
    print("Starting fit()...")

    fit_start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    fit_seconds = (
        time.perf_counter() - fit_start
    )

    print(
        f"fit() finished in "
        f"{fit_seconds:.2f} s"
    )

    # --------------------------------------------------------
    # PREDICT
    #
    # IMPORTANT:
    # Entire outer-test fold in ONE predict_proba call.
    # No external query batching.
    # --------------------------------------------------------
    print()
    print(
        "Starting predict_proba() "
        "on the FULL test fold..."
    )

    print(
        "No external query batching."
    )

    predict_start = time.perf_counter()

    proba = model.predict_proba(
        X_test
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    predict_seconds = (
        time.perf_counter() - predict_start
    )

    print(
        f"predict_proba() finished in "
        f"{predict_seconds:.2f} s"
    )

    # --------------------------------------------------------
    # Positive-class probability
    # --------------------------------------------------------
    prob = extract_positive_probability(
        model,
        proba,
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------
    metrics = calculate_metrics(
        y_test,
        prob,
    )

    gpu_stats = get_gpu_memory_stats()

    total_seconds = (
        time.perf_counter() - fold_start
    )

    fold_result = {
        "dataset": dataset_name,
        "fold": fold_number,

        # Current temporary reporting denominator:
        # all benchmark input features.
        "missing_rate":
            float(np.isnan(X).mean()),

        "outer_train_n":
            int(len(train_idx)),

        "context_n":
            int(len(X_train)),

        "test_n":
            int(len(X_test)),

        **metrics,

        "model_create_seconds":
            float(model_create_seconds),

        "fit_seconds":
            float(fit_seconds),

        "predict_seconds":
            float(predict_seconds),

        "total_seconds":
            float(total_seconds),

        **gpu_stats,
    }

    print()
    print("Fold result:")
    print(
        json.dumps(
            fold_result,
            indent=2,
            ensure_ascii=False,
        )
    )

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------
    del model
    del proba

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        fold_result,
        prob,
        y_test,
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    global_start = time.perf_counter()

    print_environment()

    # --------------------------------------------------------
    # Verify CUDA
    # --------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. "
            "Run the benchmark in GPU mode."
        )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT /
        f"causilo_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # --------------------------------------------------------
    # Save environment
    # --------------------------------------------------------
    with open(
        output_dir / "environment.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            environment_dict(),
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Dataset validation
    # --------------------------------------------------------
    (
        reference_df,
        reference_features,
        reference_y,
    ) = check_all_datasets()

    # --------------------------------------------------------
    # Create common CV splits ONCE
    # --------------------------------------------------------
    folds = build_common_folds(
        reference_y
    )

    save_split_manifest(
        reference_df,
        folds,
        output_dir,
    )

    # --------------------------------------------------------
    # Save benchmark config
    # --------------------------------------------------------
    config = {
        "model": "Causilo",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "test_mode": TEST_MODE,

        "n_estimators":
            CAUSILO_N_ESTIMATORS,

        "device":
            CAUSILO_DEVICE,

        "use_kv_cache":
            CAUSILO_USE_KV_CACHE,

        "retain_preprocessing":
            CAUSILO_RETAIN_PREPROCESSING,

        "context":
            "full outer-training fold",

        "external_query_batching":
            False,

        "external_imputation":
            False,

        "preserve_nan":
            True,

        "accuracy_threshold":
            0.5,

        "primary_metric":
            "PR_AUC",

        "feature_columns":
            reference_features,

        "drop_columns":
            DROP_COLS,

        "datasets":
            DATASETS,
    }

    with open(
        output_dir / "benchmark_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------
    print()
    print("=" * 90)
    print("Causilo benchmark")
    print(f"Output: {output_dir}")
    print(f"TEST_MODE={TEST_MODE}")
    print(
        "Context: full outer-training fold"
    )
    print(
        "External query batching: False"
    )
    print(
        "External imputation: False"
    )
    print(
        "Preserve NaN: True"
    )
    print(
        f"n_estimators="
        f"{CAUSILO_N_ESTIMATORS}"
    )
    print(
        f"use_kv_cache="
        f"{CAUSILO_USE_KV_CACHE}"
    )
    print("=" * 90)

    all_fold_results = []
    all_summary_results = []

    # --------------------------------------------------------
    # Smoke / formal dataset list
    # --------------------------------------------------------
    if TEST_MODE:
        dataset_items = [
            (
                "original",
                DATASETS["original"],
            )
        ]
    else:
        dataset_items = list(
            DATASETS.items()
        )

    # ========================================================
    # Dataset loop
    # ========================================================
    for dataset_number, (
        dataset_name,
        dataset_path,
    ) in enumerate(
        dataset_items,
        start=1,
    ):

        dataset_start = time.perf_counter()

        df = load_dataset(
            dataset_path
        )

        feature_cols = get_feature_columns(
            df
        )

        # Exact same feature ordering
        if feature_cols != reference_features:
            raise RuntimeError(
                f"{dataset_name}: feature ordering "
                "changed after validation."
            )

        prepare_start = time.perf_counter()

        X, y = dataframe_to_xy(
            df,
            feature_cols,
        )

        data_prepare_seconds = (
            time.perf_counter()
            - prepare_start
        )

        # ----------------------------------------------------
        # Dataset info
        # ----------------------------------------------------
        print()
        print("=" * 90)
        print(
            f"Dataset={dataset_name}"
        )
        print(
            f"N={len(y):,}"
        )
        print(
            f"P={X.shape[1]}"
        )
        print(
            "Positive rate="
            f"{y.mean():.6f}"
        )

        # Keep current benchmark logging convention.
        print(
            "Missing rate="
            f"{np.isnan(X).mean():.6f}"
        )

        print(
            "Data preparation="
            f"{data_prepare_seconds:.2f} s"
        )

        print("=" * 90)

        # ----------------------------------------------------
        # OOF holders
        # ----------------------------------------------------
        oof_prob = np.full(
            len(y),
            np.nan,
            dtype=np.float64,
        )

        oof_fold = np.full(
            len(y),
            -1,
            dtype=np.int16,
        )

        dataset_fold_results = []

        # ----------------------------------------------------
        # Fold selection
        # ----------------------------------------------------
        if TEST_MODE:
            fold_iter = folds[:1]
        else:
            fold_iter = folds

        # ====================================================
        # Fold loop
        # ====================================================
        for split in fold_iter:

            fold_number = split["fold"]
            train_idx = split["train_idx"]
            test_idx = split["test_idx"]

            (
                fold_result,
                prob,
                y_test,
            ) = run_one_fold(
                dataset_name=dataset_name,
                X=X,
                y=y,
                train_idx=train_idx,
                test_idx=test_idx,
                fold_number=fold_number,
            )

            oof_prob[test_idx] = prob
            oof_fold[test_idx] = fold_number

            dataset_fold_results.append(
                fold_result
            )

            all_fold_results.append(
                fold_result
            )

            # ------------------------------------------------
            # Save fold metrics incrementally
            # ------------------------------------------------
            pd.DataFrame(
                all_fold_results
            ).to_csv(
                output_dir /
                "fold_metrics.csv",
                index=False,
            )

            # ------------------------------------------------
            # Save current OOF incrementally
            # ------------------------------------------------
            current_mask = np.isfinite(
                oof_prob
            )

            partial_oof = pd.DataFrame(
                {
                    "row_index":
                        np.arange(len(y))[
                            current_mask
                        ],

                    "dataset":
                        dataset_name,

                    "fold":
                        oof_fold[
                            current_mask
                        ],

                    "y_true":
                        y[current_mask],

                    "prob_causilo":
                        oof_prob[
                            current_mask
                        ],
                }
            )

            for id_col in ID_COLS:
                if id_col in df.columns:
                    partial_oof[id_col] = (
                        df.loc[
                            current_mask,
                            id_col,
                        ].to_numpy()
                    )

            partial_oof.to_csv(
                output_dir /
                f"{dataset_name}_oof_partial.csv",
                index=False,
            )

        # ====================================================
        # Smoke test exits before pooled OOF
        # ====================================================
        if TEST_MODE:
            print()
            print("=" * 90)
            print("SMOKE TEST ONLY")
            print(
                "original Fold 1 completed."
            )
            print(
                "No complete pooled OOF "
                "summary in TEST_MODE."
            )
            print("=" * 90)

            break

        # ====================================================
        # Formal mode: ensure every row has OOF prediction
        # ====================================================
        if np.isnan(oof_prob).any():
            missing_n = int(
                np.isnan(oof_prob).sum()
            )

            raise RuntimeError(
                f"{dataset_name}: "
                f"{missing_n} OOF predictions "
                f"are missing."
            )

        if np.any(oof_fold < 1):
            raise RuntimeError(
                f"{dataset_name}: "
                "invalid OOF fold assignment."
            )

        # ----------------------------------------------------
        # Full OOF output
        # ----------------------------------------------------
        oof_df = pd.DataFrame(
            {
                "row_index":
                    np.arange(
                        len(y),
                        dtype=np.int64,
                    ),

                "dataset":
                    dataset_name,

                "fold":
                    oof_fold,

                "y_true":
                    y,

                "prob_causilo":
                    oof_prob,
            }
        )

        for id_col in ID_COLS:
            if id_col in df.columns:
                oof_df[id_col] = (
                    df[id_col].to_numpy()
                )

        oof_df.to_csv(
            output_dir /
            f"{dataset_name}_oof.csv",
            index=False,
        )

        # Remove partial file after success
        partial_path = (
            output_dir /
            f"{dataset_name}_oof_partial.csv"
        )

        if partial_path.exists():
            partial_path.unlink()

        # ----------------------------------------------------
        # POOLED OOF metrics
        # ----------------------------------------------------
        pooled_metrics = calculate_metrics(
            y,
            oof_prob,
        )

        fold_df = pd.DataFrame(
            dataset_fold_results
        )

        dataset_seconds = (
            time.perf_counter()
            - dataset_start
        )

        summary = {
            "dataset":
                dataset_name,

            "N":
                int(len(y)),

            "P":
                int(X.shape[1]),

            "positive_rate":
                float(y.mean()),

            "missing_rate":
                float(np.isnan(X).mean()),

            # --------------------------------------------
            # Primary reported OOF metrics
            # --------------------------------------------
            "OOF_Accuracy":
                pooled_metrics[
                    "Accuracy"
                ],

            "OOF_ROC_AUC":
                pooled_metrics[
                    "ROC_AUC"
                ],

            "OOF_PR_AUC":
                pooled_metrics[
                    "PR_AUC"
                ],

            "OOF_Brier":
                pooled_metrics[
                    "Brier"
                ],

            # --------------------------------------------
            # Fold metric distribution
            # --------------------------------------------
            "Fold_Accuracy_mean":
                float(
                    fold_df[
                        "Accuracy"
                    ].mean()
                ),

            "Fold_Accuracy_std":
                float(
                    fold_df[
                        "Accuracy"
                    ].std(ddof=1)
                ),

            "Fold_ROC_AUC_mean":
                float(
                    fold_df[
                        "ROC_AUC"
                    ].mean()
                ),

            "Fold_ROC_AUC_std":
                float(
                    fold_df[
                        "ROC_AUC"
                    ].std(ddof=1)
                ),

            "Fold_PR_AUC_mean":
                float(
                    fold_df[
                        "PR_AUC"
                    ].mean()
                ),

            "Fold_PR_AUC_std":
                float(
                    fold_df[
                        "PR_AUC"
                    ].std(ddof=1)
                ),

            "Fold_Brier_mean":
                float(
                    fold_df[
                        "Brier"
                    ].mean()
                ),

            "Fold_Brier_std":
                float(
                    fold_df[
                        "Brier"
                    ].std(ddof=1)
                ),

            # --------------------------------------------
            # Runtime
            # --------------------------------------------
            "fit_seconds_mean":
                float(
                    fold_df[
                        "fit_seconds"
                    ].mean()
                ),

            "predict_seconds_mean":
                float(
                    fold_df[
                        "predict_seconds"
                    ].mean()
                ),

            "total_seconds_mean":
                float(
                    fold_df[
                        "total_seconds"
                    ].mean()
                ),

            "dataset_total_seconds":
                float(dataset_seconds),

            # --------------------------------------------
            # Memory
            # --------------------------------------------
            "peak_allocated_GiB_max":
                float(
                    fold_df[
                        "peak_allocated_GiB"
                    ].max()
                ),

            "peak_reserved_GiB_max":
                float(
                    fold_df[
                        "peak_reserved_GiB"
                    ].max()
                ),
        }

        all_summary_results.append(
            summary
        )

        pd.DataFrame(
            all_summary_results
        ).to_csv(
            output_dir /
            "summary.csv",
            index=False,
        )

        print()
        print("-" * 90)
        print(
            f"{dataset_name} pooled OOF:"
        )
        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
            )
        )
        print("-" * 90)

        del X
        del y
        del df
        del oof_prob

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # Final
    # ========================================================
    total_hours = (
        time.perf_counter()
        - global_start
    ) / 3600

    print()
    print("=" * 90)
    print(
        f"Finished in "
        f"{total_hours:.2f} hours"
    )
    print(
        f"Results: {output_dir}"
    )
    print("=" * 90)


# ============================================================
# ENTRY
# ============================================================

if __name__ == "__main__":
    main()