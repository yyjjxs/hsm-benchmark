#!/usr/bin/env python3
"""
TabPFN-3.5 MIMIC-IV missingness benchmark.

Default:
    original dataset + Fold 1 only (smoke test)

After smoke test succeeds:
    set TEST_MODE = False
    -> six missingness scenes x 10 folds

Protocol:
- TabPFN-3.5, NOT TabPFN-3.5-Fast
- 10-fold StratifiedKFold
- shuffle=True
- random_state=42
- full outer-training fold
- no external imputation
- NaN preserved
- no test samples in training/context
- PR-AUC = sklearn average_precision_score
- pooled OOF final metrics
"""

import os

# Avoid excessive CPU threading
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "8"

import gc
import hashlib
import json
import platform
import random
import shutil
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion


# ============================================================
# 1. User settings
# ============================================================

SEED = 42
N_SPLITS = 10

# True:
#   only original + Fold 1
# False:
#   all six scenes x 10 folds
TEST_MODE = False

# Full outer-training fold.
# Do NOT truncate to 50k for TabPFN-3.5 in this benchmark.
MAX_CONTEXT_ROWS = None

# Use official internal memory handling.
MEMORY_SAVING_MODE = "auto"

# Show TabPFN's own progress where available.
SHOW_PROGRESS_BAR = True


BASE = Path("/root/autodl-fs/Tab")

DATA_FILES = {
    "original": BASE / "cleaned_mimic_4h_for_ml.csv",
    **{
        f"missing_{rate}":
            BASE
            / "clinical_missing_outputs_no_label_panel_only"
            / f"simulated_missing_rate_{rate}.csv"
        for rate in (50, 60, 70, 80, 90)
    },
}

OUTPUT_ROOT = BASE / "tabpfn35_missingness_benchmark"

ID_COLS = [
    "subject_id",
    "hadm_id",
    "stay_id",
]

DROP_COLS = ID_COLS + [
    "label",
    "icu_intime",
    "time_boundary",
]

METRICS = [
    "Accuracy",
    "ROC_AUC",
    "PR_AUC",
    "Brier",
]


# ============================================================
# 2. Utilities
# ============================================================

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def save_json(path, value):
    path = Path(path)

    tmp = path.with_name(path.name + ".tmp")

    tmp.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    tmp.replace(path)


def save_csv(path, frame):
    path = Path(path)

    tmp = path.with_name(path.name + ".tmp")

    frame.to_csv(
        tmp,
        index=False,
    )

    tmp.replace(path)


def evaluate_metrics(y_true, y_prob, threshold=0.5):

    y_pred = (y_prob >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),

        # Paper definition of PR-AUC in this benchmark:
        # sklearn average precision
        "PR_AUC": average_precision_score(y_true, y_prob),

        "Brier": brier_score_loss(y_true, y_prob),
    }


# ============================================================
# 3. Data loading
# ============================================================

def load_dataset(path):

    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError(
            f"{path}: label column missing"
        )

    # Match existing benchmark convention
    if (
        "gender" in df.columns
        and df["gender"].dtype == "O"
    ):
        df["gender"] = df["gender"].map(
            {
                "M": 1,
                "F": 0,
            }
        )

    X_df = df.drop(
        columns=[
            c
            for c in DROP_COLS
            if c in df.columns
        ]
    ).copy()

    non_numeric = (
        X_df
        .select_dtypes(exclude=[np.number])
        .columns
        .tolist()
    )

    if non_numeric:
        raise ValueError(
            f"{path}: non-numeric features: "
            f"{non_numeric}"
        )

    label = df["label"]

    if (
        label.isna().any()
        or not label.isin([0, 1]).all()
    ):
        raise ValueError(
            f"{path}: labels must be 0/1"
        )

    y = label.to_numpy(
        dtype=np.int64
    )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            f"{path}: both classes are required"
        )

    # Keep NaN.
    # No imputation.
    X = X_df.to_numpy(
        dtype=np.float32
    )

    return (
        df,
        X_df,
        X,
        y,
    )


# ============================================================
# 4. Verify the six missingness datasets
# ============================================================

def verify_alignment():

    print(
        "Checking all six datasets...",
        flush=True,
    )

    (
        base,
        base_X,
        _,
        y,
    ) = load_dataset(
        DATA_FILES["original"]
    )

    available_ids = [
        c
        for c in ID_COLS
        if c in base.columns
    ]

    keys = (
        available_ids
        + ["label"]
    )

    base_keys = (
        base[keys]
        .reset_index(drop=True)
        .copy()
    )

    # row_index is provenance only.
    # It is NOT a feature.
    base_keys.insert(
        0,
        "row_index",
        np.arange(len(base)),
    )

    for name, path in DATA_FILES.items():

        (
            current,
            current_X,
            _,
            current_y,
        ) = load_dataset(path)

        if len(current) != len(base):
            raise ValueError(
                f"{name}: sample count differs"
            )

        if not np.array_equal(
            y,
            current_y,
        ):
            raise ValueError(
                f"{name}: label sequence differs"
            )

        if (
            list(current_X.columns)
            != list(base_X.columns)
        ):
            raise ValueError(
                f"{name}: feature columns/order differ"
            )

        for col in available_ids:

            if col not in current.columns:
                raise ValueError(
                    f"{name}: ID column "
                    f"{col} missing"
                )

            pd.testing.assert_series_equal(
                base[col],
                current[col],
                check_dtype=False,
                check_exact=True,
            )

        print(
            f"  {name}: "
            f"row count, label sequence, "
            f"feature columns OK; "
            f"ID columns checked: "
            f"{available_ids}",
            flush=True,
        )

    if not available_ids:

        print(
            "NOTE: no ID columns. "
            "These checks do NOT prove row identity. "
            "Cross-scene matching assumes that "
            "the missingness-generation procedure "
            "preserved the original CSV row order. "
            "row_index is only the CSV row position.",
            flush=True,
        )

    if np.bincount(y).min() < N_SPLITS:
        raise ValueError(
            "Not enough samples in each class "
            "for ten-fold CV"
        )

    # IMPORTANT:
    # Create the folds ONCE.
    # All six missingness scenes reuse them.
    folds = list(
        StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=SEED,
        ).split(
            np.zeros(len(y)),
            y,
        )
    )

    return (
        base_keys,
        list(base_X.columns),
        folds,
    )


# ============================================================
# 5. Create TabPFN-3.5
# ============================================================

def create_model():

    seed_all()

    model = (
        TabPFNClassifier
        .create_default_for_version(
            ModelVersion.V3_5,

            # Explicit GPU
            device="cuda",

            # Reproducibility
            random_state=SEED,

            # Official internal memory-saving mechanism.
            # Does NOT truncate our outer-training fold.
            memory_saving_mode=MEMORY_SAVING_MODE,

            # Useful during smoke test
            show_progress_bar=SHOW_PROGRESS_BAR,
        )
    )

    return model


# ============================================================
# 6. Evaluate one missingness scene
# ============================================================

def evaluate_dataset(
    name,
    path,
    folds,
    output_dir,
):

    (
        df,
        X_df,
        X,
        y,
    ) = load_dataset(path)

    # TEMPORARY:
    # match your current benchmark code.
    # Formal paper later changes denominator
    # to the 39 maskable clinical variables.
    missing_rate = float(
        X_df
        .isna()
        .mean()
        .mean()
    )

    # ----------------------------------------
    # OOF table
    # ----------------------------------------

    oof = pd.DataFrame(
        {
            "row_index":
                np.arange(len(df))
        }
    )

    for col in ID_COLS:

        if col in df.columns:
            oof[col] = (
                df[col]
                .to_numpy()
            )

    oof["true_label"] = y

    oof["fold"] = 0

    oof["prob_tabpfn35"] = np.nan


    records = []


    print(
        "\n"
        + "=" * 90,
        flush=True,
    )

    print(
        f"Dataset={name}",
        flush=True,
    )

    print(
        f"N={len(y):,}",
        flush=True,
    )

    print(
        f"P={X.shape[1]}",
        flush=True,
    )

    print(
        f"Positive rate="
        f"{y.mean():.6f}",
        flush=True,
    )

    print(
        f"Missing rate="
        f"{missing_rate:.6f}",
        flush=True,
    )

    print(
        "=" * 90,
        flush=True,
    )


    # ========================================================
    # Fold loop
    # ========================================================

    for fold_id, (
        train_idx,
        test_idx,
    ) in enumerate(
        folds,
        start=1,
    ):

        # Smoke test:
        # original Fold 1 only
        if (
            TEST_MODE
            and fold_id > 1
        ):
            break


        X_train = X[train_idx]
        y_train = y[train_idx]

        X_test = X[test_idx]
        y_test = y[test_idx]


        # ----------------------------------------
        # Full outer-training context
        # ----------------------------------------

        if MAX_CONTEXT_ROWS is not None:

            raise ValueError(
                "This TabPFN-3.5 benchmark "
                "currently enforces full "
                "outer-training context. "
                "MAX_CONTEXT_ROWS must be None."
            )


        print(
            f"\nFold {fold_id}/{N_SPLITS}",
            flush=True,
        )

        print(
            f"Outer train: "
            f"{len(train_idx):,}",
            flush=True,
        )

        print(
            f"Train/context: "
            f"{len(y_train):,}",
            flush=True,
        )

        print(
            f"Test: "
            f"{len(test_idx):,}",
            flush=True,
        )

        print(
            f"Train positive rate: "
            f"{y_train.mean():.6f}",
            flush=True,
        )

        print(
            f"Test positive rate: "
            f"{y_test.mean():.6f}",
            flush=True,
        )

        print(
            f"Train missing rate: "
            f"{np.isnan(X_train).mean():.6f}",
            flush=True,
        )

        print(
            f"Test missing rate: "
            f"{np.isnan(X_test).mean():.6f}",
            flush=True,
        )


        model = None
        prediction = None

        fold_start = time.perf_counter()


        try:

            gc.collect()

            torch.cuda.empty_cache()

            torch.cuda.reset_peak_memory_stats(
                0
            )


            # ================================================
            # Model creation
            # ================================================

            model_start = time.perf_counter()

            model = create_model()

            model_create_seconds = (
                time.perf_counter()
                - model_start
            )


            print(
                "\nStarting fit()...",
                flush=True,
            )

            torch.cuda.synchronize()

            fit_start = time.perf_counter()

            # Keep NaNs.
            # No external preprocessing/imputation.
            model.fit(
                X_train,
                y_train,
            )

            torch.cuda.synchronize()

            fit_seconds = (
                time.perf_counter()
                - fit_start
            )


            print(
                f"fit() finished in "
                f"{fit_seconds:.2f} s",
                flush=True,
            )


            # ================================================
            # FULL TEST PREDICTION
            # ================================================

            print(
                "\nStarting predict_proba() "
                "on the FULL test fold...",
                flush=True,
            )

            print(
                "No external query batching.",
                flush=True,
            )


            torch.cuda.synchronize()

            pred_start = time.perf_counter()


            prediction = (
                model.predict_proba(
                    X_test
                )
            )


            torch.cuda.synchronize()


            predict_seconds = (
                time.perf_counter()
                - pred_start
            )


            print(
                f"predict_proba() finished in "
                f"{predict_seconds:.2f} s",
                flush=True,
            )


            # ================================================
            # Validate predictions
            # ================================================

            prediction = np.asarray(
                prediction
            )


            expected_shape = (
                len(test_idx),
                2,
            )


            if (
                prediction.shape
                != expected_shape
            ):

                raise RuntimeError(
                    "Unexpected prediction shape: "
                    f"{prediction.shape}; "
                    f"expected "
                    f"{expected_shape}"
                )


            if not np.isfinite(
                prediction
            ).all():

                raise RuntimeError(
                    "Predictions contain "
                    "NaN or Inf"
                )


            if (
                (prediction < 0).any()
                or
                (prediction > 1).any()
            ):

                raise RuntimeError(
                    "Predictions outside "
                    "[0, 1]"
                )


            if not np.allclose(
                prediction.sum(axis=1),
                1.0,
                atol=1e-4,
            ):

                raise RuntimeError(
                    "Prediction rows "
                    "do not sum to 1"
                )


            classes = getattr(
                model,
                "classes_",
                None,
            )


            if (
                classes is None
                or
                not np.array_equal(
                    np.asarray(classes),
                    np.array([0, 1]),
                )
            ):

                raise RuntimeError(
                    "Cannot verify probability "
                    "column order. "
                    f"classes_={classes}"
                )


            p = (
                prediction[:, 1]
                .astype(float)
            )


            # ================================================
            # Metrics
            # ================================================

            scores = evaluate_metrics(
                y_test,
                p,
            )


            oof.loc[
                test_idx,
                "fold",
            ] = fold_id


            oof.loc[
                test_idx,
                "prob_tabpfn35",
            ] = p


            record = {
                "dataset": name,
                "fold": fold_id,

                "missing_rate":
                    missing_rate,

                "outer_train_n":
                    len(train_idx),

                "context_n":
                    len(y_train),

                "test_n":
                    len(test_idx),

                **scores,

                "model_create_seconds":
                    model_create_seconds,

                "fit_seconds":
                    fit_seconds,

                "predict_seconds":
                    predict_seconds,

                "total_seconds":
                    time.perf_counter()
                    - fold_start,

                "peak_allocated_GiB":
                    torch.cuda
                    .max_memory_allocated(0)
                    / 2**30,

                "peak_reserved_GiB":
                    torch.cuda
                    .max_memory_reserved(0)
                    / 2**30,
            }


            records.append(record)


            # Save after each completed fold
            save_csv(
                output_dir
                / f"{name}_fold_metrics.csv",

                pd.DataFrame(records),
            )


            save_csv(
                output_dir
                / f"{name}_oof.csv",

                oof,
            )


            save_json(
                output_dir
                / (
                    f"{name}_fold_"
                    f"{fold_id}_diagnostics.json"
                ),
                {
                    "dataset": name,
                    "fold": fold_id,

                    "model_version":
                        "TabPFN-3.5",

                    "model_version_enum":
                        str(ModelVersion.V3_5),

                    "context_setting":
                        "full_outer_train",

                    "external_query_batching":
                        False,

                    "memory_saving_mode":
                        MEMORY_SAVING_MODE,

                    "show_progress_bar":
                        SHOW_PROGRESS_BAR,

                    "classes":
                        (
                            classes.tolist()
                            if hasattr(
                                classes,
                                "tolist",
                            )
                            else classes
                        ),

                    "torch_peak_allocated_GiB":
                        (
                            torch.cuda
                            .max_memory_allocated(0)
                            / 2**30
                        ),

                    "torch_peak_reserved_GiB":
                        (
                            torch.cuda
                            .max_memory_reserved(0)
                            / 2**30
                        ),
                },
            )


            print(
                "\nFold result:",
                flush=True,
            )

            print(
                json.dumps(
                    record,
                    indent=2,
                    default=str,
                ),
                flush=True,
            )


        except Exception:

            error_text = (
                traceback.format_exc()
            )


            error_path = (
                output_dir
                / (
                    f"{name}_fold_"
                    f"{fold_id}_error.txt"
                )
            )


            error_path.write_text(
                error_text,
                encoding="utf-8",
            )


            print(
                "\nFold failed.",
                flush=True,
            )

            print(
                "The script will NOT "
                "silently reduce context size "
                "or skip samples.",
                flush=True,
            )

            print(
                f"Error log saved to:\n"
                f"{error_path}",
                flush=True,
            )


            raise


        finally:

            if model is not None:

                del model


            model = None
            prediction = None


            gc.collect()

            torch.cuda.empty_cache()


    # ========================================================
    # Smoke-test mode
    # ========================================================

    if TEST_MODE:

        print(
            "\n"
            + "=" * 90,
            flush=True,
        )

        print(
            "SMOKE TEST ONLY",
            flush=True,
        )

        print(
            "original Fold 1 completed.",
            flush=True,
        )

        print(
            "No complete pooled OOF "
            "summary is calculated "
            "in TEST_MODE.",
            flush=True,
        )

        print(
            "=" * 90,
            flush=True,
        )

        return None


    # ========================================================
    # Full 10-fold pooled OOF
    # ========================================================

    if (
        oof["prob_tabpfn35"]
        .isna()
        .any()
        or
        (oof["fold"] == 0).any()
    ):

        raise RuntimeError(
            "Incomplete OOF; "
            "refusing to calculate "
            "final summary"
        )


    pooled = evaluate_metrics(
        y,
        oof[
            "prob_tabpfn35"
        ].to_numpy(),
    )


    fold_df = pd.DataFrame(
        records
    )


    summary = {
        "dataset": name,

        "model":
            "TabPFN-3.5",

        "n":
            len(y),

        "features":
            X.shape[1],

        "positive_rate":
            float(y.mean()),

        "missing_rate":
            missing_rate,

        "context_setting":
            "full_outer_train",

        "external_query_batching":
            False,

        "memory_saving_mode":
            MEMORY_SAVING_MODE,

        "PR_AUC_definition":
            "average_precision_score",

        **{
            f"OOF_{key}": value
            for key, value
            in pooled.items()
        },
    }


    # Fold-level descriptive stats
    for key in METRICS:

        summary[
            f"Fold_{key}_mean"
        ] = (
            fold_df[key]
            .mean()
        )

        summary[
            f"Fold_{key}_sd"
        ] = (
            fold_df[key]
            .std(ddof=1)
        )


    summary[
        "Mean_fit_seconds"
    ] = (
        fold_df[
            "fit_seconds"
        ].mean()
    )


    summary[
        "Mean_predict_seconds"
    ] = (
        fold_df[
            "predict_seconds"
        ].mean()
    )


    summary[
        "Mean_total_seconds"
    ] = (
        fold_df[
            "total_seconds"
        ].mean()
    )


    save_csv(
        output_dir
        / f"{name}_summary.csv",

        pd.DataFrame(
            [summary]
        ),
    )


    return summary


# ============================================================
# 7. Main
# ============================================================

def main():

    seed_all()


    # ----------------------------------------
    # CUDA checks
    # ----------------------------------------

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable"
        )


    print(
        f"Python: {sys.version}",
        flush=True,
    )

    print(
        f"PyTorch: {torch.__version__}",
        flush=True,
    )

    print(
        f"CUDA runtime: "
        f"{torch.version.cuda}",
        flush=True,
    )

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}",
        flush=True,
    )

    print(
        f"GPU total memory: "
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GiB",
        flush=True,
    )


    # ----------------------------------------
    # Input file checks
    # ----------------------------------------

    for path in DATA_FILES.values():

        if not path.is_file():

            raise FileNotFoundError(
                path
            )


    # ----------------------------------------
    # Verify cross-scene consistency
    # ----------------------------------------

    (
        keys,
        features,
        folds,
    ) = verify_alignment()


    # ----------------------------------------
    # Output directory
    # ----------------------------------------

    output_dir = (
        OUTPUT_ROOT
        / datetime.now().strftime(
            "tabpfn35_%Y%m%d_%H%M%S_%f"
        )
    )


    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )


    # ----------------------------------------
    # Shared split manifest
    # ----------------------------------------

    manifest = keys.copy()

    manifest["fold"] = 0


    for fold_id, (
        _,
        test_idx,
    ) in enumerate(
        folds,
        start=1,
    ):

        manifest.loc[
            test_idx,
            "fold",
        ] = fold_id


    save_csv(
        output_dir
        / "split_manifest.csv",
        manifest,
    )


    # ----------------------------------------
    # Save run configuration
    # ----------------------------------------

    run_config = {

        "model":
            "TabPFN-3.5",

        "model_version_enum":
            str(ModelVersion.V3_5),

        "seed":
            SEED,

        "n_splits":
            N_SPLITS,

        "split_level":
            "ICU stay",

        "test_mode":
            TEST_MODE,

        "max_context_rows":
            MAX_CONTEXT_ROWS,

        "context_setting":
            "full_outer_train",

        "external_query_batching":
            False,

        "memory_saving_mode":
            MEMORY_SAVING_MODE,

        "show_progress_bar":
            SHOW_PROGRESS_BAR,

        "features":
            features,

        "data_files":
            {
                k: str(v)
                for k, v
                in DATA_FILES.items()
            },

        "metrics":
            METRICS,

        "PR_AUC_definition":
            "average_precision_score",

        "threshold":
            0.5,

        "missing_rate_denominator":
            (
                "all input features "
                "(temporary benchmark convention)"
            ),

        "gpu":
            torch.cuda.get_device_name(0),

        "gpu_total_GiB":
            (
                torch.cuda
                .get_device_properties(0)
                .total_memory
                / 2**30
            ),

        "python":
            sys.version,

        "torch":
            torch.__version__,

        "numpy":
            np.__version__,

        "pandas":
            pd.__version__,

        "sklearn":
            sklearn.__version__,

        "platform":
            platform.platform(),
    }


    save_json(
        output_dir
        / "run_config.json",

        run_config,
    )


    # Save this script for reproducibility
    if (
        "__file__" in globals()
        and
        Path(__file__).is_file()
    ):

        shutil.copy2(
            __file__,
            output_dir
            / "script_snapshot.py",
        )


    print(
        "\n"
        + "=" * 90,
        flush=True,
    )

    print(
        "TabPFN-3.5 benchmark",
        flush=True,
    )

    print(
        f"Output: {output_dir}",
        flush=True,
    )

    print(
        f"TEST_MODE={TEST_MODE}",
        flush=True,
    )

    print(
        "Context: full outer-training fold",
        flush=True,
    )

    print(
        "External query batching: False",
        flush=True,
    )

    print(
        f"memory_saving_mode="
        f"{MEMORY_SAVING_MODE}",
        flush=True,
    )

    print(
        "=" * 90,
        flush=True,
    )


    start = time.perf_counter()

    summaries = []


    # Smoke test:
    # original only.
    if TEST_MODE:

        scenes = {
            "original":
                DATA_FILES["original"]
        }

    else:

        scenes = DATA_FILES


    for name, path in scenes.items():

        summary = evaluate_dataset(
            name,
            path,
            folds,
            output_dir,
        )


        if summary is not None:

            summaries.append(
                summary
            )


            save_csv(
                output_dir
                / "all_summary.csv",

                pd.DataFrame(
                    summaries
                ),
            )


    total_hours = (
        time.perf_counter()
        - start
    ) / 3600


    print(
        "\n"
        + "=" * 90,
        flush=True,
    )

    print(
        f"Finished in "
        f"{total_hours:.2f} hours",
        flush=True,
    )

    print(
        f"Results: "
        f"{output_dir}",
        flush=True,
    )

    print(
        "=" * 90,
        flush=True,
    )


if __name__ == "__main__":
    main()