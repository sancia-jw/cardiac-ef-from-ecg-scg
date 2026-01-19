# model_evaluation.py
# -*- coding: utf-8 -*-
"""
EF% Top-30 Feature Benchmark — Extended Model Zoo (Python 3.12-safe)

Reads:
  - features CSV (default): C:\\CS\\DMD\\results\\features.csv

Writes (to results_dir):
  - results_top30_models.csv
  - top30_features.csv
  - preds_<best_model>.csv
  - preds_blend_top3.csv
  - run_meta.json

What this script does (high-level):
1) Load features.csv and keep numeric columns.
2) Hold-out split (80/20) using stratification by EF quintiles.
3) Feature selection on TRAIN ONLY using:
     RandomForest importance + permutation importance + mutual information
   Then select Top-K (default 30).
4) Evaluate a "model zoo" using 5-fold CV on TRAIN ONLY, then fit on full train and score on TEST.
5) Save a results table + predictions.

Run:
  python model_evaluation.py
  python model_evaluation.py --csv C:\\path\\to\\features.csv --results_dir C:\\path\\to\\results
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor, VotingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVR, SVR
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")


def log(msg: str) -> None:
    print(msg)


# -------------------- Optional libs --------------------
HAS_CAT = HAS_EBM = HAS_PYGAM = HAS_TABNET = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except Exception:
    pass

try:
    from interpret.glassbox import ExplainableBoostingRegressor
    HAS_EBM = True
except Exception:
    pass

try:
    from pygam import LinearGAM, s
    HAS_PYGAM = True

    class PygamRegressor(BaseEstimator, RegressorMixin):
        """Tiny sklearn wrapper around pygam."""
        def __init__(self, lam: float = 0.6, max_iter: int = 5000):
            self.lam = lam
            self.max_iter = max_iter
            self._gam = None

        def fit(self, X, y):
            X = np.asarray(X)
            n_features = X.shape[1]
            terms = sum([s(i) for i in range(n_features)])
            self._gam = LinearGAM(terms, lam=self.lam, max_iter=self.max_iter).fit(X, y)
            return self

        def predict(self, X):
            return self._gam.predict(np.asarray(X))

except Exception:
    pass

try:
    from pytorch_tabnet.tab_model import TabNetRegressor
    HAS_TABNET = True
except Exception:
    pass


# -------------------- Safe RadiusNeighbors wrapper --------------------
class SafeRadiusKNNRegressor(BaseEstimator, RegressorMixin):
    """
    Try RadiusNeighborsRegressor; if predict() fails due to "no neighbors",
    fall back to a KNN regressor.

    Motivation: radius models can be strong but brittle. This keeps your run from crashing.
    """

    def __init__(
        self,
        radius: float = 1.0,
        weights: str = "distance",
        leaf_size: int = 30,
        p: int = 2,
        metric: str = "minkowski",
        fallback_k: int = 15,
    ):
        self.radius = radius
        self.weights = weights
        self.leaf_size = leaf_size
        self.p = p
        self.metric = metric
        self.fallback_k = fallback_k

        self._rnr = None
        self._knn = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self._rnr = RadiusNeighborsRegressor(
            radius=self.radius,
            weights=self.weights,
            leaf_size=self.leaf_size,
            p=self.p,
            metric=self.metric,
        )
        self._rnr.fit(X, y)

        # Always fit fallback KNN (guaranteed predictions)
        self._knn = KNeighborsRegressor(
            n_neighbors=self.fallback_k, weights="distance", p=self.p, metric=self.metric
        )
        self._knn.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        try:
            preds = self._rnr.predict(X)
            if np.isnan(preds).any():
                knn_preds = self._knn.predict(X)
                nan_mask = np.isnan(preds)
                preds[nan_mask] = knn_preds[nan_mask]
            return preds
        except Exception:
            return self._knn.predict(X)


# -------------------- CLI / Config --------------------
@dataclass
class Config:
    random_state: int = 42
    test_size: float = 0.20
    top_k: int = 30
    n_splits_cv: int = 5
    n_jobs: int = -1


def make_bins(y: pd.Series, q: int = 5) -> pd.Series:
    """Bins for stratification (quintiles by default)."""
    try:
        return pd.qcut(y, q=q, labels=False, duplicates="drop")
    except Exception:
        return pd.cut(y, bins=q, labels=False, duplicates="drop")


def needs_scaling(model_name: str) -> bool:
    """Heuristic: models that usually want scaling."""
    scale_list = [
        "SVR",
        "NuSVR",
        "KNN",
        "RadiusNeighbors",
        "SafeRadius",
        "Ridge",
        "GPR",
        "Nystroem",
        "RFF",
        "RBFSampler",
        "GAM",
        "EBM",
        "TabNet",
    ]
    return any(k in model_name for k in scale_list)


def make_pipe(model_name: str, model, feature_names: List[str]) -> Pipeline:
    """Build preprocessing + model pipeline."""
    if needs_scaling(model_name):
        pre = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    else:
        pre = SimpleImputer(strategy="median")

    preproc = ColumnTransformer(
        transformers=[("num", pre, feature_names)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("pre", preproc), ("model", model)])


def select_top_features(Xtr: pd.DataFrame, ytr: pd.Series, cfg: Config, results_dir: Path) -> List[str]:
    """
    Train-only top-K feature selection using:
      - RF impurity importance
      - permutation importance (on train)
      - mutual information
    Then rank-sum those three ranks.
    """
    log("\n[info] Selecting Top features via RF + Permutation + MI (train-only)...")

    imp_median = SimpleImputer(strategy="median")
    Xtr_imp = pd.DataFrame(imp_median.fit_transform(Xtr), columns=Xtr.columns, index=Xtr.index)

    rf_ranker = RandomForestRegressor(n_estimators=1200, random_state=cfg.random_state, n_jobs=cfg.n_jobs)
    rf_ranker.fit(Xtr_imp, ytr)

    rf_imp = pd.Series(rf_ranker.feature_importances_, index=Xtr.columns)
    rf_rank = rf_imp.rank(ascending=False, method="average")

    perm = permutation_importance(
        rf_ranker,
        Xtr_imp,
        ytr,
        n_repeats=10,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )
    perm_imp = pd.Series(perm.importances_mean, index=Xtr.columns).fillna(0.0)
    perm_rank = perm_imp.rank(ascending=False, method="average")

    mi_vals = mutual_info_regression(Xtr_imp, ytr, random_state=cfg.random_state)
    mi_imp = pd.Series(mi_vals, index=Xtr.columns).fillna(0.0)
    mi_rank = mi_imp.rank(ascending=False, method="average")

    rank_sum = (rf_rank + perm_rank + mi_rank).sort_values()
    selected = list(rank_sum.index[: cfg.top_k])

    pd.Series(selected).to_csv(results_dir / "top30_features.csv", index=False)
    log(f"[info] Selected {len(selected)} features → saved to top30_features.csv")
    return selected


def make_models(cfg: Config) -> Dict[str, object]:
    """Your extended model zoo."""
    models: Dict[str, object] = {}

    # Keep: "local/kernel-ish" core
    models["KNN_5"] = KNeighborsRegressor(n_neighbors=5, weights="uniform", metric="euclidean")
    models["SVR_rbf"] = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    models["AdaBoost_depth3"] = AdaBoostRegressor(random_state=cfg.random_state)

    # KNN family
    models["KNN_3"] = KNeighborsRegressor(n_neighbors=3, weights="uniform", metric="euclidean")
    models["KNN_7"] = KNeighborsRegressor(n_neighbors=7, weights="uniform", metric="euclidean")
    models["KNN_11_manhattan"] = KNeighborsRegressor(n_neighbors=11, weights="uniform", metric="manhattan")
    models["KNN_15_distance"] = KNeighborsRegressor(n_neighbors=15, weights="distance", metric="euclidean")

    # Safe radius neighbors
    models["SafeRadius(radius=1.0)"] = SafeRadiusKNNRegressor(
        radius=1.0, weights="distance", metric="minkowski", p=2, fallback_k=15
    )

    # SVR variants
    models["SVR_rbf_C3_e0.20"] = SVR(kernel="rbf", C=3.0, epsilon=0.20)
    models["SVR_rbf_C30_e0.05"] = SVR(kernel="rbf", C=30.0, epsilon=0.05)
    models["SVR_rbf_C10_e0.01"] = SVR(kernel="rbf", C=10.0, epsilon=0.01)
    models["NuSVR_rbf_nu0.5_C10"] = NuSVR(kernel="rbf", C=10.0, nu=0.5)

    # Bagging SVR
    models["BaggingSVR_50"] = BaggingRegressor(
        estimator=SVR(kernel="rbf", C=10.0, epsilon=0.1),
        n_estimators=50,
        max_samples=0.8,
        max_features=1.0,
        bootstrap=True,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )

    # GPR
    models["GPR_RQ"] = GaussianProcessRegressor(
        kernel=1.0 * RationalQuadratic(length_scale=1.0, alpha=0.5) + WhiteKernel(noise_level=1.0),
        alpha=0.0,
        normalize_y=True,
        random_state=cfg.random_state,
    )

    # Kernel feature maps -> Ridge
    models["Nystroem(RBF)->Ridge"] = Pipeline([
        ("feats", Nystroem(kernel="rbf", n_components=800, random_state=cfg.random_state)),
        ("ridge", Ridge(alpha=1.0, random_state=cfg.random_state)),
    ])
    models["RFF(RBF)->Ridge"] = Pipeline([
        ("feats", RBFSampler(n_components=1500, random_state=cfg.random_state)),
        ("ridge", Ridge(alpha=1.0, random_state=cfg.random_state)),
    ])

    # Stronger AdaBoost
    models["AdaBoost_depth4"] = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=4, random_state=cfg.random_state),
        n_estimators=300,
        learning_rate=0.03,
        random_state=cfg.random_state,
    )

    # ExtraTrees
    models["ExtraTrees"] = ExtraTreesRegressor(
        n_estimators=1200,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
        min_samples_leaf=2,
    )

    # Voting regressor
    vote = [
        ("knn", KNeighborsRegressor(n_neighbors=5)),
        ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.1)),
        ("et", ExtraTreesRegressor(n_estimators=600, random_state=cfg.random_state, n_jobs=cfg.n_jobs)),
    ]
    models["Vote(KNN5,SVR,ET)"] = VotingRegressor(estimators=vote, weights=[2.0, 2.0, 1.0])

    # Optional extras
    if HAS_CAT:
        models["CatBoost"] = CatBoostRegressor(
            n_estimators=1500,
            depth=6,
            learning_rate=0.03,
            random_seed=cfg.random_state,
            verbose=False,
            loss_function="RMSE",
        )
    if HAS_EBM:
        models["EBM"] = ExplainableBoostingRegressor(interactions=10, max_bins=256, random_state=cfg.random_state)
    if HAS_PYGAM:
        models["GAM"] = PygamRegressor(lam=0.6, max_iter=5000)
    if HAS_TABNET:
        models["TabNet"] = TabNetRegressor(
            n_d=16,
            n_a=16,
            n_steps=3,
            gamma=1.3,
            n_independent=2,
            n_shared=2,
            lambda_sparse=1e-4,
            optimizer_params=dict(lr=2e-2),
            seed=cfg.random_state,
            verbose=0,
        )

    return models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=r"C:\CS\DMD\results\features.csv")
    parser.add_argument("--results_dir", type=str, default=r"C:\CS\DMD\results")
    args = parser.parse_args()

    cfg = Config()

    csv_path = Path(args.csv)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    log(f"[info] Reading data from: {csv_path}")
    log(f"[info] Writing outputs to: {results_dir}")

    df = pd.read_csv(csv_path)
    if "EF_percent" not in df.columns:
        raise ValueError("Target 'EF_percent' not found in CSV.")

    y = pd.to_numeric(df["EF_percent"], errors="coerce").astype(float)

    # Keep only numeric predictors
    X = df.select_dtypes(include=[np.number]).drop(columns=["EF_percent"], errors="ignore").copy()

    # Drop empty / constant / ID-ish columns
    X = X.dropna(axis=1, how="all")
    const_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    if const_cols:
        log(f"[info] Dropping constant cols: {const_cols[:10]}{' (+more)' if len(const_cols) > 10 else ''}")
        X = X.drop(columns=const_cols)

    id_like = [c for c in X.columns if any(tok in c.lower() for tok in ["id", "patient", "subject", "record", "study", "uid"])]
    if id_like:
        log(f"[info] Dropping likely ID cols: {id_like}")
        X = X.drop(columns=id_like)

    log(f"[info] Usable features after clean: {X.shape[1]}")

    bins = make_bins(y, 5)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=bins,
    )
    log(f"[info] Train shape: {Xtr.shape} | Test shape: {Xte.shape}")

    selected = select_top_features(Xtr, ytr, cfg, results_dir)
    Xtr_sel = Xtr[selected].copy()
    Xte_sel = Xte[selected].copy()

    models = make_models(cfg)
    log(f"[info] Models to evaluate: {len(models)}")

    cv = KFold(n_splits=cfg.n_splits_cv, shuffle=True, random_state=cfg.random_state)

    rows = []
    pred_cols: Dict[str, np.ndarray] = {"y_true": yte.values}

    for name, mdl in models.items():
        pipe = make_pipe(name, mdl, Xtr_sel.columns.tolist())

        try:
            cv_scores = cross_val_score(
                pipe,
                Xtr_sel,
                ytr,
                scoring="neg_mean_absolute_error",
                cv=cv,
                n_jobs=cfg.n_jobs,
            )
            cv_mae_mean = -float(np.mean(cv_scores))
            cv_mae_std = float(np.std(cv_scores))

            pipe.fit(Xtr_sel, ytr)

            # TabNet sometimes wants numpy arrays
            if "TabNet" in name:
                yhat = pipe.named_steps["model"].predict(Xte_sel.values)
            else:
                yhat = pipe.predict(Xte_sel)

            test_mae = float(mean_absolute_error(yte, yhat))
            test_r2 = float(r2_score(yte, yhat))

            rows.append({
                "model": name,
                "cv_mae_mean": cv_mae_mean,
                "cv_mae_std": cv_mae_std,
                "test_mae": test_mae,
                "test_r2": test_r2,
            })
            pred_cols[name] = yhat

            log(f"{name:24s} CV MAE={cv_mae_mean:.3f}±{cv_mae_std:.3f} | TEST MAE={test_mae:.3f} R²={test_r2:.3f}")

        except Exception as e:
            log(f"[warn] {name} failed: {e}")

    results = pd.DataFrame(rows).sort_values(["test_mae", "cv_mae_mean"])
    results_path = results_dir / "results_top30_models.csv"
    results.to_csv(results_path, index=False)
    log(f"\n[info] Saved model table → {results_path}")

    # Save preds for best model + a blend
    if not results.empty:
        best_model = results.iloc[0]["model"]
        log(f"[info] Best by test MAE: {best_model}")

        safe_name = (
            str(best_model)
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(">", "to")
            .replace("-", "_")
        )

        best_pred_path = results_dir / f"preds_{safe_name}.csv"
        pd.DataFrame({"y_true": yte.values, "y_pred": pred_cols[best_model]}).to_csv(best_pred_path, index=False)
        log(f"[info] Saved best model preds → {best_pred_path}")

        eligible = results[results["test_mae"] <= 7.0]["model"].tolist()
        top3 = (eligible if len(eligible) >= 3 else results["model"].tolist())[:3]

        if len(top3) >= 2:
            blend = np.mean([pred_cols[m] for m in top3], axis=0)
            blend_mae = float(mean_absolute_error(yte, blend))
            blend_r2 = float(r2_score(yte, blend))
            log(f"[info] Blend(top3={top3}) TEST MAE={blend_mae:.3f} R²={blend_r2:.3f}")

            blend_path = results_dir / "preds_blend_top3.csv"
            pd.DataFrame({"y_true": yte.values, "y_blend": blend}).to_csv(blend_path, index=False)
            log(f"[info] Saved blend preds → {blend_path}")

    # Save run meta
    meta = {
        **asdict(cfg),
        "optional_libs": {
            "catboost": HAS_CAT,
            "ebm": HAS_EBM,
            "pygam": HAS_PYGAM,
            "tabnet": HAS_TABNET,
        },
        "selected_features": selected,
    }
    with open(results_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log("[info] Saved run_meta.json")
    log("\n[done] Model benchmark complete.")


if __name__ == "__main__":
    main()
