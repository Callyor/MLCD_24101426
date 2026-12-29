# -*- coding: utf-8 -*-
"""特征工程模块：标准化 + PCA 降维管线。

与 Notebook 对应关系：
- 方案 1 标准化流水线        ←→ cell[15]
- 方案 2 标准化 + PCA 降维   ←→ cell[16]

设计原则（与 Notebook 一致，不要破坏公平比较）：
- 所有预处理（StandardScaler / PCA）**只在训练数据上 fit**，验证与测试只 transform。
- 因此本模块提供 fit / transform 分离的接口，以及「从已训练对象里抽取特征参数」的能力，
  不必为了拿到特征统计量而重跑一遍 PCA。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# ---------------------------------------------------------------- 构建
def make_feature_pipeline(use_scaler: bool = True,
                          use_pca: bool = True,
                          n_components: float = 0.95,
                          clf=None,
                          seed: int = None) -> Pipeline:
    """构建标准化的特征管线（可选 PCA），clf 为空时只做特征变换。"""
    seed = config.SEED if seed is None else seed
    steps = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    if use_pca:
        steps.append(("pca", PCA(n_components=n_components, random_state=seed,
                                svd_solver="randomized")))
    if clf is not None:
        steps.append(("clf", clf))
    return Pipeline(steps=steps)


def fit_features(X_train: np.ndarray, **kwargs) -> Pipeline:
    """只在训练数据上拟合特征管线（不含分类器）。"""
    pipe = make_feature_pipeline(**kwargs)
    pipe.fit(X_train)
    return pipe


def transform(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    """用已拟合的管线做变换。"""
    return pipe.transform(X)


# ---------------------------------------------------------------- 存取
def save_featurizer(pipe: Pipeline, path: Path) -> Path:
    """保存拟合好的特征管线（scaler/pca），便于测试集直接 transform。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path


def load_featurizer(path: Path) -> Pipeline:
    return joblib.load(path)


# ---------------------------------------------------------------- 摘要
def summarize_pipeline(pipe: Pipeline) -> Dict:
    """抽取管线中的特征统计量（不重新训练，直接从已拟合对象读取）。"""
    info: Dict = {"steps": [name for name, _ in pipe.steps], "has_scaler": False,
                  "has_pca": False}
    if "scaler" in pipe.named_steps:
        sc = pipe.named_steps["scaler"]
        info["has_scaler"] = True
        info["scaler"] = {
            "type": type(sc).__name__,
            "n_features_in": int(getattr(sc, "n_features_in_", 0)),
            "mean_first5": [float(v) for v in np.ravel(sc.mean_)[:5]] if hasattr(sc, "mean_") else None,
            "scale_first5": [float(v) for v in np.ravel(sc.scale_)[:5]] if hasattr(sc, "scale_") else None,
        }
    if "pca" in pipe.named_steps:
        pca = pipe.named_steps["pca"]
        info["has_pca"] = True
        evr = getattr(pca, "explained_variance_ratio_", None)
        info["pca"] = {
            "n_components": int(getattr(pca, "n_components_", 0)),
            "n_components_in": int(getattr(pca, "n_features_in_", 0)),
            "variance_retained": float(np.sum(evr)) if evr is not None else None,
            "top10_component_ratio": [float(v) for v in evr[:10]] if evr is not None else None,
            "random_state": getattr(pca, "random_state", None),
        }
    if "clf" in pipe.named_steps:
        clf = pipe.named_steps["clf"]
        params = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                  for k, v in clf.get_params().items()}
        info["clf"] = {"type": type(clf).__name__, "params": params}
    return info


# ---------------------------------------------------------------- 汇总产物
def save_feature_summary(out_dir: Path = None) -> Dict[str, str]:
    """把三个已训练对象里的特征信息导出成模块产物：

    - lr_pipeline_spec.json      : LR 最优管线的 scaler/PCA 参数
    - rf_pipeline_spec.json      : RF 最优管线的 scaler/PCA 参数
    - final_model_spec.json      : 交付模型管线结构
    - pca_explained_variance.csv : PCA 每个主成分的解释方差占比
    """
    out_dir = Path(out_dir or config.ARTIFACT_FEATURES)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    # 1) 从 GridSearchCV 的 best_estimator_ 里取管线（已是拟合好的）
    gs_sources = {"lr": config.GS_LR_PKL, "rf": config.GS_RF_PKL}
    best_pipes = {}
    for name, pkl in gs_sources.items():
        if not pkl.exists():
            continue
        gs = joblib.load(pkl)
        pipe = gs.best_estimator_
        best_pipes[name] = pipe
        spec = summarize_pipeline(pipe)
        spec["source_file"] = pkl.name
        spec["best_params"] = {k: (v if isinstance(v, (int, float, str, bool))
                                   else str(v)) for k, v in gs.best_params_.items()}
        spec["best_cv_score"] = float(gs.best_score_)
        p = out_dir / f"{name}_pipeline_spec.json"
        p.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        written[p.name] = str(p)

    # 2) 交付模型
    if config.FINAL_MODEL.exists():
        model = joblib.load(config.FINAL_MODEL)
        spec = summarize_pipeline(model)
        spec["source_file"] = config.FINAL_MODEL.name
        p = out_dir / "final_model_spec.json"
        p.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        written[p.name] = str(p)
        best_pipes.setdefault("final", model)

    # 3) PCA 主成分解释方差（取优先顺序：final > rf > lr）
    pca = None
    for key in ("final", "rf", "lr"):
        pipe = best_pipes.get(key)
        if pipe is not None and "pca" in pipe.named_steps:
            pca = pipe.named_steps["pca"]
            break
    if pca is not None and getattr(pca, "explained_variance_ratio_", None) is not None:
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)
        p_csv = out_dir / "pca_explained_variance.csv"
        with open(p_csv, "w", newline="", encoding="utf-8-sig") as f:
            f.write("component,explained_variance_ratio,cumulative_ratio\n")
            for i, (r, c) in enumerate(zip(evr, cum), start=1):
                f.write(f"{i},{r:.8f},{c:.8f}\n")
        written[p_csv.name] = str(p_csv)

    # 4) 兜底：已训练对象不在了（如 gs_*.pkl / final_model.joblib 被删除）时，
    #    把管线「设计规格」按 Notebook 的实现原样记录下来，保证信息不丢。
    if not written:
        spec = {
            "note": "原已拟合对象（gs_lr_full.pkl / gs_rf_full.pkl / final_model.joblib）不存在，"
                    "以下为依据 Notebook cell[15]/cell[16] 与超参记录重建的管线设计规格；"
                    "如需真实统计量（PCA 解释方差等），用 src/models.py 重训后调用本函数即可导出。",
            "seed": config.SEED,
            "pipelines": {
                "方案1_标准化": {
                    "steps": ["StandardScaler"],
                    "适用": "逻辑回归 / SVM / KNN",
                    "notebook_cell": "cell[15]",
                },
                "方案2_标准化+PCA": {
                    "steps": ["StandardScaler", "PCA(n_components=0.95, random_state=24101426, svd_solver='randomized')"],
                    "适用": "逻辑回归 / 随机森林（本实验实际使用的主方案）",
                    "notebook_cell": "cell[16]",
                },
            },
            "best_params_from_log": {
                "LogisticRegression": {"clf__C": 0.01, "cv_mean": 0.4059,
                                       "source": "experiments/experiment_log.csv → E003"},
                "RandomForestClassifier": {"clf__max_depth": 20, "clf__n_estimators": 150,
                                           "cv_mean": 0.4407,
                                           "source": "experiments/experiment_log.csv → E005b"},
            },
            "fit_rule": "所有 scaler / PCA 只在训练集 fit，验证集与测试集只 transform（R4 公平比较）",
        }
        p = out_dir / "feature_pipeline_config.json"
        p.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        written[p.name] = str(p)

    return written
