# -*- coding: utf-8 -*-
"""评估模块：统一评估函数、交叉验证明细导出、指标汇总。

与 Notebook 对应关系：
- 通用评估函数 evaluate() ←→ cell[23]（所有模型统一调用，只在训练数据上做 5 折 CV）
- 交叉验证设置           ←→ cell[17]（StratifiedKFold, n_splits=5, shuffle=True, SEED）

纪律（与 Notebook 保持一致，不能破）：
- 调参 / 选模型只看训练集 CV 与验证集。
- 测试集**只在最终模型确定后评估一次**，通过 final_test_evaluation() 显式调用。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config


def make_cv(n_splits: int = None, seed: int = None) -> StratifiedKFold:
    """统一的 5 折分层交叉验证（全 notebook / 全模块共用同一套划分）。"""
    n_splits = n_splits or config.CV_FOLDS
    seed = config.SEED if seed is None else seed
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def evaluate(model, X, y, name: str = "model", cv=None,
             scoring: str = "accuracy") -> tuple:
    """在**训练数据**上做 K 折 CV，返回 (均值, 标准差)。与 cell[23] 口径一致。"""
    cv = cv or make_cv()
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"{name:<30s} CV-{scoring}: {scores.mean():.4f} ± {scores.std():.4f}")
    return float(scores.mean()), float(scores.std())


def final_test_evaluation(model, X_test, y_test, class_names: Optional[List[str]] = None,
                          save_dir: Path = None) -> Dict:
    """最终模型在封存测试集上评估一次，并落盘指标 / 混淆矩阵 / 分类报告。"""
    class_names = class_names or config.CLASS_NAMES
    save_dir = Path(save_dir or config.ARTIFACT_METRICS)
    save_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names,
                                   digits=4, output_dict=True)

    np.savetxt(save_dir / "test_confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(class_names), comments="")
    (save_dir / "test_classification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"test_accuracy": acc, "n_test": int(len(y_test)), "model": type(model).__name__}
    (save_dir / "test_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"测试集 accuracy: {acc:.4f}  (n={len(y_test)})")
    return result


# ---------------------------------------------------------------- 汇总产物
def export_cv_results(gs, out_csv: Path, top_k: Optional[int] = None) -> Path:
    """把 GridSearchCV 的 cv_results_ 全量导出成 CSV（这是调参全过程的数据）。"""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res = gs.cv_results_
    keys = [k for k in res.keys() if k.startswith("param_") or k.startswith("split")]
    keys += ["mean_test_score", "std_test_score", "rank_test_score",
             "mean_fit_time", "mean_score_time"]

    rows = []
    for i in range(len(res["mean_test_score"])):
        row = {}
        for k in keys:
            if k not in res:
                continue
            v = res[k][i]
            if k.startswith("param_"):
                row[k.replace("param_", "参数.")] = v
            elif k.startswith("split"):
                row[k] = f"{v:.4f}" if isinstance(v, (float, np.floating)) else v
            elif isinstance(v, (float, np.floating)):
                row[k] = f"{v:.4f}"
            else:
                row[k] = v
        rows.append(row)

    rows.sort(key=lambda r: float(r.get("rank_test_score", 1e9)))
    if top_k:
        rows = rows[:top_k]
    fields = list({k for r in rows for k in r.keys()})
    # 让关键列排在前面
    lead = ["rank_test_score", "mean_test_score", "std_test_score"]
    fields = [f for f in lead if f in fields] + [f for f in fields if f not in lead]

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out_csv


# ---------------------------------------------------------------- CNN 测试集指标
def save_cnn_test_metrics(out_dir: Path = None, weights: Optional[Path] = None) -> Dict[str, str]:
    """用现有 CNN 权重在官方测试集上推理一次，把结果按评估模块落盘。

    说明：这不是重新训练，只是**推理**（10000 张图，CPU 几十秒），
    用于把 Notebook 里 cell[29] / cell[31] 已经跑出来的测试集结论固化成文件：
    准确率、混淆矩阵、每类 P/R/F1、Top 混淆对、置信度分布。
    """
    import torch
    from .data_processing import unpickle
    from .models import SimpleCNN, load_cnn_weights

    out_dir = Path(out_dir or config.ARTIFACT_METRICS)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    weights = Path(weights or (config.PROJECT_ROOT / "cnn_final.pth"))
    if not weights.exists():
        weights = config.CNN_WEIGHTS
    if not weights.exists():
        return written

    # 读取官方测试集（封存集，只在这里用一次）
    d = unpickle(config.RAW_DIR / "test_batch")
    x = d[b"data"].astype(np.float32) / 255.0
    y = np.asarray(d[b"labels"], dtype=np.int64)
    x = x.reshape(-1, 3, 32, 32)
    del d

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_cnn_weights(SimpleCNN(), weights, device=device)

    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            xb = torch.from_numpy(x[i:i + 256]).to(device)
            logits = model(xb)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    y_prob = np.concatenate(probs)

    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, target_names=config.CLASS_NAMES,
                                   digits=4, output_dict=True)
    acc = float(accuracy_score(y, y_pred))

    # 1) 总体指标
    metrics = {
        "weights_file": weights.name,
        "n_test": int(len(y)),
        "test_accuracy": acc,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "error_count": int((y_pred != y).sum()),
        "error_rate": float((y_pred != y).mean()),
        "device": device,
        "note": "由 src/evaluate.py 用现有权重推理复算，与 Notebook cell[29] 口径一致",
    }
    p = out_dir / "cnn_test_metrics.json"
    p.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    written[p.name] = str(p)

    # 2) 混淆矩阵
    p_cm = out_dir / "cnn_confusion_matrix.csv"
    with open(p_cm, "w", newline="", encoding="utf-8-sig") as f:
        f.write("真实\\预测," + ",".join(config.CLASS_NAMES) + "\n")
        for name, row in zip(config.CLASS_NAMES, cm):
            f.write(name + "," + ",".join(str(int(v)) for v in row) + "\n")
    written[p_cm.name] = str(p_cm)

    # 3) 每类明细
    p_cls = out_dir / "cnn_per_class_report.csv"
    with open(p_cls, "w", newline="", encoding="utf-8-sig") as f:
        f.write("class,precision,recall,f1-score,support\n")
        for name in config.CLASS_NAMES:
            r = report[name]
            f.write(f"{name},{r['precision']:.4f},{r['recall']:.4f},{r['f1-score']:.4f},{int(r['support'])}\n")
    written[p_cls.name] = str(p_cls)

    # 4) Top 混淆对
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(config.CLASS_NAMES[i], config.CLASS_NAMES[j], int(off[i, j]))
             for i in range(len(config.CLASS_NAMES))
             for j in range(len(config.CLASS_NAMES)) if off[i, j] > 0]
    pairs.sort(key=lambda t: -t[2])
    p_pair = out_dir / "cnn_top_confusions.csv"
    with open(p_pair, "w", newline="", encoding="utf-8-sig") as f:
        f.write("rank,true_class,pred_class,count\n")
        for k, (a, b, c) in enumerate(pairs[:15], start=1):
            f.write(f"{k},{a},{b},{c}\n")
    written[p_pair.name] = str(p_pair)

    # 5) 置信度分布（正确 vs 错误）
    conf = y_prob.max(axis=1)
    corr = conf[y_pred == y]
    wrong = conf[y_pred != y]
    stats = {
        "correct": {"n": int(len(corr)), "mean": float(corr.mean()) if len(corr) else None,
                    "median": float(np.median(corr)) if len(corr) else None},
        "wrong": {"n": int(len(wrong)), "mean": float(wrong.mean()) if len(wrong) else None,
                  "median": float(np.median(wrong)) if len(wrong) else None},
    }
    p_conf = out_dir / "cnn_confidence_stats.json"
    p_conf.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    written[p_conf.name] = str(p_conf)

    # 6) 预测向量存档（可复现后续分析，约 10MB）
    p_npz = out_dir / "cnn_test_predictions.npz"
    np.savez_compressed(p_npz, y_true=y.astype(np.int8), y_pred=y_pred.astype(np.int8),
                        y_prob=y_prob.astype(np.float16))
    written[p_npz.name] = str(p_npz)

    return written


def save_metrics_summary(out_dir: Path = None) -> Dict[str, str]:
    """汇总两个层次的结果：

    1. experiments/experiment_log.csv  → metrics_summary.csv / metrics_summary.json
       （去重、按实验 ID 归类，便于写报告时直接引用）
    2. GridSearchCV 的完整 CV 明细     → cv_results_lr.csv / cv_results_rf.csv
    """
    out_dir = Path(out_dir or config.ARTIFACT_METRICS)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    # ---------- 1) 实验记录表汇总（去重） ----------
    if config.EXPERIMENT_LOG.exists():
        raw = config.EXPERIMENT_LOG.read_text(encoding="gbk", errors="replace")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        header = lines[0].split(",")

        seen = set()          # 用整行内容判重：只有完全相同才算重复
        records = []          # 保序保留所有不重复行
        exact_dup = []        # 被判定为完全重复而丢弃的行号（1 起，不含表头）
        id_count = {}         # 每个实验 ID 出现次数（含合法的一次多设计）
        for n, ln in enumerate(lines[1:], start=1):
            parts = ln.split(",")
            key = tuple(parts)
            if key in seen:
                exact_dup.append(n)
                continue
            seen.add(key)
            records.append(parts)
            id_count[parts[0]] = id_count.get(parts[0], 0) + 1

        p = out_dir / "metrics_summary.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            for parts in records:
                w.writerow(parts)
        written["metrics_summary.csv"] = str(p)

        summary = {
            "source": config.EXPERIMENT_LOG.name,
            "source_encoding": "gbk",
            "n_rows_raw": len(lines) - 1,
            "n_rows_after_dedup": len(records),
            "exact_duplicate_rows": exact_dup,
            "ids_appearing_multiple_times": {k: v for k, v in id_count.items() if v > 1},
            "dedup_rule": "仅删除所有列完全相同的重复行；同一实验ID下不同设计的行（如 A/B 两组对照）全部保留",
            "experiments": [],
        }
        for parts in records:
            row = dict(zip(header, parts + [""] * (len(header) - len(parts))))
            summary["experiments"].append(row)
        pj = out_dir / "metrics_summary.json"
        pj.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        written["metrics_summary.json"] = str(pj)

    # ---------- 2) CV 明细 ----------
    import joblib
    for name, pkl in (("lr", config.GS_LR_PKL), ("rf", config.GS_RF_PKL)):
        if not pkl.exists():
            continue
        gs = joblib.load(pkl)
        p_csv = export_cv_results(gs, out_dir / f"cv_results_{name}.csv")
        written[p_csv.name] = str(p_csv)

    return written
