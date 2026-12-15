"""Hyperparameter tuning for the LightGBM main model (Step 13e of EDA_ML_with_main_model.ipynb).

Scope agreed with the team:
  * tuned:     tree shape  (num_leaves, max_depth, min_child_samples, min_child_weight)
               sampling    (subsample + subsample_freq, colsample_bytree)
               other       (learning_rate, n_estimators via early stopping, max_bin,
                            cat_smooth, max_cat_to_onehot, scale_pos_weight)
  * NOT tuned: explicit penalties reg_alpha (L1), reg_lambda (L2), min_split_gain, cat_l2
               -> left at LightGBM defaults.
  * judge:     validation AUC (the notebook's "referee" split). The tuned validation score is
               therefore optimistic; df_test stays untouched.

Data steps are copied from the notebook unchanged (cells 1, 3, 29, 48, 53, 79, 81), and the
script checks that the default LightGBM reproduces the notebook's validation AUC.

Run:  uv run python tune_lightgbm.py [--trials 100]
Output: tuning_results/  (trials.csv, summary.txt, optuna.db to resume)
"""
import argparse
import inspect
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- notebook constants (cell 1)
DATA_PATH = "data/application_train.csv"
RANDOM_STATE = 42
VALID_SIZE = 0.15
TEST_SIZE = 0.15
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
# LightGBM · default, cell 85 output (3 decimals)
NOTEBOOK_DEFAULT_AUC = 0.766

OUT = Path("tuning_results")


# ---------------------------------------------------------------- notebook functions (cells 3, 29, 48, 53)
def reduce_memory(df):
    for col in df.select_dtypes(include="float").columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include="integer").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def split_data(data, valid_size=VALID_SIZE, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    rest, test = train_test_split(
        data, test_size=test_size, random_state=random_state)
    train, valid = train_test_split(rest, test_size=valid_size / (1 - test_size),
                                    random_state=random_state)
    return train, valid, test


def clean_application(data):
    data = data.copy()
    NOT_EMPLOYED = "Not employed"
    data["DAYS_EMPLOYED_ANOM"] = (
        data["DAYS_EMPLOYED"] == 365243).astype("int8")
    data.loc[data["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    data.loc[data["CODE_GENDER"] == "XNA", "CODE_GENDER"] = np.nan
    data.loc[data["NAME_FAMILY_STATUS"] ==
             "Unknown", "NAME_FAMILY_STATUS"] = np.nan
    is_org_xna = data["ORGANIZATION_TYPE"] == "XNA"
    data.loc[is_org_xna, "ORGANIZATION_TYPE"] = NOT_EMPLOYED
    data.loc[is_org_xna & data["OCCUPATION_TYPE"].isna(),
             "OCCUPATION_TYPE"] = NOT_EMPLOYED
    data["AGE_YEARS"] = -data["DAYS_BIRTH"] / 365.25
    data["YEARS_EMPLOYED"] = -data["DAYS_EMPLOYED"] / 365.25
    return data


def add_features(data):
    data = data.copy()
    ext = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    data["CREDIT_INCOME_RATIO"] = data["AMT_CREDIT"] / data["AMT_INCOME_TOTAL"]
    data["ANNUITY_INCOME_RATIO"] = data["AMT_ANNUITY"] / \
        data["AMT_INCOME_TOTAL"]
    data["CREDIT_TERM"] = data["AMT_ANNUITY"] / data["AMT_CREDIT"]
    data["GOODS_CREDIT_RATIO"] = data["AMT_GOODS_PRICE"] / data["AMT_CREDIT"]
    data["EMPLOYED_AGE_RATIO"] = data["YEARS_EMPLOYED"] / data["AGE_YEARS"]
    data["INCOME_PER_PERSON"] = data["AMT_INCOME_TOTAL"] / \
        data["CNT_FAM_MEMBERS"]
    data["EXT_SOURCE_MEAN"] = data[ext].mean(axis=1)
    data["EXT_SOURCE_MIN"] = data[ext].min(axis=1)
    return data.replace([np.inf, -np.inf], np.nan)


def prepare_for_model(data):
    data = add_features(clean_application(data))
    X = data.drop(columns=[TARGET, ID_COL])
    y = data[TARGET].astype(int)
    text_cols = [
        c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    X[text_cols] = X[text_cols].astype(
        object).where(X[text_cols].notna(), np.nan)
    return X, y


def load_data():
    df_full = reduce_memory(pd.read_csv(DATA_PATH))
    df, df_valid, _df_test = split_data(
        df_full)          # df_test is never used here
    X_train, y_train = prepare_for_model(df)
    X_valid, y_valid = prepare_for_model(df_valid)

    # cell 79: text columns -> category, categories from train only
    text_cols = [
        c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    cats = {c: pd.Index(X_train[c].dropna().unique()) for c in text_cols}

    def to_tree_format(X):
        X = X.copy()
        for c in text_cols:
            X[c] = pd.Categorical(X[c], categories=cats[c])
        return X

    Xt_train, Xt_valid = to_tree_format(X_train), to_tree_format(X_valid)

    # cell 81: 90% fit / 10% stopping set from train
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        Xt_train, y_train, test_size=0.10, stratify=y_train, random_state=RANDOM_STATE)
    return X_fit, X_stop, y_fit, y_stop, Xt_valid, y_valid


# ---------------------------------------------------------------- training + scoring
def lgb_eval_args(model, X_eval, y_eval):
    if "eval_X" in inspect.signature(model.fit).parameters:
        return dict(eval_X=X_eval, eval_y=y_eval)
    return dict(eval_set=[(X_eval, y_eval)])


def fit_and_score(params, data, seed=RANDOM_STATE):
    """Same recipe as notebook cell 85: n_estimators=5000 ceiling, early stopping 100 on the stopping set."""
    X_fit, X_stop, y_fit, y_stop, X_valid, y_valid = data
    model = lgb.LGBMClassifier(
        n_estimators=5000, random_state=seed, verbose=-1, **params)
    t0 = time.time()
    model.fit(X_fit, y_fit, eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)],
              **lgb_eval_args(model, X_stop, y_stop))
    p_valid = model.predict_proba(X_valid)[:, 1]
    p_fit = model.predict_proba(X_fit)[:, 1]
    auc_va = roc_auc_score(y_valid, p_valid)
    return model, p_valid, {
        "roc_auc_valid": auc_va,
        "roc_auc_train": roc_auc_score(y_fit, p_fit),
        "train_valid_gap": roc_auc_score(y_fit, p_fit) - auc_va,
        "pr_auc_valid": average_precision_score(y_valid, p_valid),
        "brier_valid": brier_score_loss(y_valid, p_valid),
        "mean_pred_prob_valid": float(p_valid.mean()),
        "trees": model.best_iteration_,
        "seconds": time.time() - t0,
    }


# notebook's "LightGBM · default"
DEFAULT_PARAMS = {"learning_rate": 0.05}


def suggest_params(trial, pos_weight_balanced):
    """Search space: groups B (tree shape), C (sampling), D (other). No explicit penalties."""
    weighting = trial.suggest_categorical(
        "weighting", ["none", "sqrt", "balanced"])
    return {
        # fixed in the search, varied in stage 2
        "learning_rate": 0.05,
        # B · tree shape
        "num_leaves": trial.suggest_int("num_leaves", 8, 256, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 5, 6, 7, 8, 10, 12]),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 1000, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1e-3, 10, log=True),
        # C · sampling
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
        # D · other
        "max_bin": trial.suggest_categorical("max_bin", [63, 127, 255, 511]),
        "cat_smooth": trial.suggest_float("cat_smooth", 1, 100, log=True),
        "max_cat_to_onehot": trial.suggest_int("max_cat_to_onehot", 4, 32, log=True),
        "scale_pos_weight": {"none": 1.0, "sqrt": float(np.sqrt(pos_weight_balanced)),
                             "balanced": pos_weight_balanced}[weighting],
    }


# The notebook default expressed in the search space, enqueued as trial 0
DEFAULT_AS_TRIAL = {"weighting": "none", "num_leaves": 31, "max_depth": -1, "min_child_samples": 20,
                    "min_child_weight": 1e-3, "subsample": 1.0, "colsample_bytree": 1.0, "max_bin": 255,
                    "cat_smooth": 10.0, "max_cat_to_onehot": 4}


def calibration_table(y, p, groups=10):
    cal = pd.DataFrame({"pred": p, "actual": np.asarray(y)})
    cal["group"] = pd.qcut(cal["pred"], groups,
                           labels=False, duplicates="drop")
    return cal.groupby("group")[["pred", "actual"]].mean()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print("Loading data (same steps as the notebook) ...", flush=True)
    data = load_data()
    y_fit, y_valid = data[2], data[5]
    pos_weight_balanced = float((y_fit == 0).sum() / (y_fit == 1).sum())
    print(
        f"fit {len(y_fit):,} · stop {len(data[3]):,} · valid {len(y_valid):,} rows")

    # 1) Reproduce the notebook's default model
    default_model, p_default, default_scores = fit_and_score(
        DEFAULT_PARAMS, data)
    print(f"\n[check] default LightGBM: valid AUC {default_scores['roc_auc_valid']:.4f} "
          f"(notebook {NOTEBOOK_DEFAULT_AUC}) · trees {default_scores['trees']}", flush=True)
    if abs(round(default_scores["roc_auc_valid"], 3) - NOTEBOOK_DEFAULT_AUC) > 0.001:
        raise SystemExit(
            "Default model does not reproduce the notebook score: data differs, stopping.")

    # 2) Stage 1: Optuna search at learning_rate 0.05
    study = optuna.create_study(
        study_name="lgbm_no_penalties", direction="maximize",
        storage=f"sqlite:///{OUT / 'optuna.db'}", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE, n_startup_trials=20, multivariate=True))
    if len(study.trials) == 0:
        study.enqueue_trial(DEFAULT_AS_TRIAL)

    def objective(trial):
        params = suggest_params(trial, pos_weight_balanced)
        _, _, scores = fit_and_score(params, data)
        for k, v in scores.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("params_full", json.dumps(params))
        return scores["roc_auc_valid"]

    def progress(study, trial):
        print(f"  trial {trial.number:>3} · AUC {trial.value:.4f} · best {study.best_value:.4f} · "
              f"trees {trial.user_attrs['trees']:>4} · {trial.user_attrs['seconds']:.0f}s", flush=True)

    n_done = sum(
        t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    remaining = max(0, args.trials - n_done)
    print(
        f"\nStage 1: {remaining} Optuna trials (learning_rate fixed at 0.05)", flush=True)
    study.optimize(objective, n_trials=remaining, callbacks=[progress])

    trials = study.trials_dataframe()
    trials.to_csv(OUT / "trials.csv", index=False)
    best_params = json.loads(study.best_trial.user_attrs["params_full"])

    # 3) Stage 2: same settings, smaller learning rates
    print("\nStage 2: best settings at smaller learning rates", flush=True)
    lr_rows = []
    for lr in [0.05, 0.02, 0.01]:
        _, p, s = fit_and_score({**best_params, "learning_rate": lr}, data)
        lr_rows.append({"learning_rate": lr, **s})
        print(
            f"  lr {lr}: AUC {s['roc_auc_valid']:.4f} · trees {s['trees']} · {s['seconds']:.0f}s", flush=True)
    lr_table = pd.DataFrame(lr_rows).set_index("learning_rate")
    best_lr = lr_table["roc_auc_valid"].idxmax()
    final_params = {**best_params, "learning_rate": float(best_lr)}

    # 4) Noise check: final settings with 5 seeds (seed changes row/column sampling)
    print("\nNoise check: final settings with 5 random seeds", flush=True)
    seed_rows = []
    for seed in range(5):
        _, _, s = fit_and_score(final_params, data, seed=seed)
        seed_rows.append({"seed": seed, **s})
    seed_table = pd.DataFrame(seed_rows).set_index("seed")

    # 5) Final model, calibration, parameter importance
    _, p_final, final_scores = fit_and_score(final_params, data)
    try:
        importance = pd.Series(
            optuna.importance.get_param_importances(study)).round(3)
    except Exception as e:                     # fANOVA needs enough finished trials
        importance = pd.Series({"(not available)": str(e)})

    # Same model with weighting removed, to isolate what scale_pos_weight does
    no_weight = None
    if final_params["scale_pos_weight"] != 1.0:
        _, _, no_weight = fit_and_score(
            {**final_params, "scale_pos_weight": 1.0}, data)

    compare = pd.DataFrame(
        {"LightGBM · default": default_scores, "LightGBM · tuned": final_scores})
    if no_weight:
        compare["LightGBM · tuned, no weighting"] = pd.Series(no_weight)
    calib = pd.concat({"default": calibration_table(y_valid, p_default),
                       "tuned": calibration_table(y_valid, p_final)}, axis=1)

    with pd.option_context("display.float_format", "{:,.4f}".format, "display.width", 160):
        report = "\n".join([
            "LIGHTGBM TUNING · no explicit penalties (reg_alpha, reg_lambda, min_split_gain, cat_l2 at defaults)",
            "Judged on the VALIDATION split -> tuned validation scores are optimistic. Test split untouched.",
            f"Trials: {len(study.trials)} · balanced scale_pos_weight = {pos_weight_balanced:.2f}",
            "", "== Final parameters ==", json.dumps(final_params, indent=2),
            "", "== Default vs tuned (validation) ==", compare.to_string(),
            "", "== Learning rate (stage 2) ==", lr_table.to_string(),
            "", "== Seed noise, final settings ==", seed_table.to_string(),
            f"mean AUC {seed_table['roc_auc_valid'].mean():.4f} · std {seed_table['roc_auc_valid'].std():.4f}",
            "", "== Parameter importance (fANOVA, stage 1) ==", importance.to_string(
            ),
            "", "== Top 10 trials ==",
            trials.sort_values("value", ascending=False).head(10)
            [["number", "value"] + [c for c in trials.columns if c.startswith("params_")
                                    and c != "params_full"]].to_string(index=False),
            "", "== Calibration, 10 risk groups (validation) ==", calib.to_string(
            ),
        ])
    (OUT / "summary.txt").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
