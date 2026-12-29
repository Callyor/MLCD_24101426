# -*- coding: utf-8 -*-
"""数据处理模块：CIFAR-10 读取、校验、预处理、训练/验证/测试划分。

与 Notebook 对应关系：
- 读取 / 校验  ←→ cell[2]~cell[6]
- 预处理      ←→ cell[14]（转 float32 + 归一到 [0,1]，并展平）
- 数据划分    ←→ cell[17]（train_test_split, test_size=0.2, stratify, SEED）

本模块不修改 Notebook，只是把同样的逻辑封装成可复用函数，
并把每个阶段的结果保存成独立产物（json / csv / npz）。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from . import config


# ---------------------------------------------------------------- 读取
def unpickle(file: str | Path) -> Dict:
    """读取 CIFAR-10 的 pickle 文件（与 Notebook 中同名函数实现一致）。"""
    with open(file, "rb") as fo:
        return pickle.load(fo, encoding="bytes")


def load_cifar10(raw_dir: Path = None) -> Tuple[np.ndarray, np.ndarray,
                                                np.ndarray, np.ndarray, list]:
    """读取官方的 5 个训练 batch + 1 个测试 batch + 元信息。

    Returns
    -------
    x_train, y_train, x_test, y_test, label_names
        原始像素（uint8，形状 (N, 3072)）；标签为 int64。
    """
    raw_dir = Path(raw_dir or config.RAW_DIR)
    batch_files = [raw_dir / f"data_batch_{i}" for i in range(1, 6)]

    xs, ys = [], []
    for f in batch_files:
        d = unpickle(f)
        xs.append(d[b"data"])
        ys.append(d[b"labels"])
    x_train = np.concatenate(xs, axis=0)
    y_train = np.concatenate(ys, axis=0).astype(np.int64)

    d_test = unpickle(raw_dir / "test_batch")
    x_test = d_test[b"data"]
    y_test = np.asarray(d_test[b"labels"], dtype=np.int64)

    meta = unpickle(raw_dir / "batches.meta")
    label_names = [n.decode("utf-8") if isinstance(n, bytes) else n
                   for n in meta[b"label_names"]]
    return x_train, y_train, x_test, y_test, label_names


# ---------------------------------------------------------------- 校验
def check_dataset(x: np.ndarray, y: np.ndarray, n_classes: int = None) -> Dict:
    """数据清洗校验：形状、取值范围、缺失值、标签合法性。"""
    n_classes = n_classes or config.N_CLASSES
    info = {
        "n_samples": int(x.shape[0]),
        "feature_dim": int(x.reshape(x.shape[0], -1).shape[1]),
        "dtype": str(x.dtype),
        "pixel_min": float(np.min(x)),
        "pixel_max": float(np.max(x)),
        "nan_count": int(np.isnan(x.astype(np.float32)).sum()),
        "label_min": int(y.min()),
        "label_max": int(y.max()),
        "label_valid": bool(y.min() >= 0 and y.max() < n_classes),
        "class_counts": {int(k): int(v) for k, v in
                         zip(*np.unique(y, return_counts=True))},
    }
    return info


# ---------------------------------------------------------------- 预处理
def preprocess(x: np.ndarray) -> np.ndarray:
    """转 float32 并归一到 [0,1]（与 cell[14] 一致）。保持原始形状。"""
    return x.astype(np.float32) / 255.0


def flatten(x: np.ndarray) -> np.ndarray:
    """展平成 (N, 3072)，供传统机器学习模型使用。"""
    return x.reshape(x.shape[0], -1)


# ---------------------------------------------------------------- 划分
def split_xy(x_train: np.ndarray, y_train: np.ndarray,
             x_test: np.ndarray, y_test: np.ndarray,
             test_size: float = None, seed: int = None):
    """从原始训练集分层切出验证集；官方测试集保持封存。

    与 cell[17] 完全一致：stratify=y_train, random_state=SEED。
    """
    test_size = config.TEST_SIZE if test_size is None else test_size
    seed = config.SEED if seed is None else seed
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=test_size, stratify=y_train, random_state=seed
    )
    return x_tr, y_tr, x_val, y_val, x_test, y_test


# ---------------------------------------------------------------- 存档
def save_split_npz(path: Path = None, flattened: bool = True) -> Path:
    """完整重建数据划分并存成 npz（需要原始 CIFAR-10 数据存在）。

    注意：这是「重建」流程；若只想读取已有 data_split.npz，请用 load_split()。
    """
    path = Path(path or config.SPLIT_NPZ)
    x_train, y_train, x_test, y_test, _ = load_cifar10()
    x_train, x_test = preprocess(x_train), preprocess(x_test)
    x_tr, y_tr, x_val, y_val, x_te, y_te = split_xy(x_train, y_train, x_test, y_test)
    if flattened:
        x_tr, x_val, x_te = flatten(x_tr), flatten(x_val), flatten(x_te)
    np.savez(path, x_tr=x_tr, y_tr=y_tr, x_val=x_val, y_val=y_val,
             x_test=x_te, y_test=y_te)
    return path


def load_split(path: Path = None, mmap: bool = True) -> Dict[str, np.ndarray]:
    """加载已有的 data_split.npz。

    mmap=True 时数组以只读内存映射方式打开，不会把 700MB 全部读进内存。
    """
    path = Path(path or config.SPLIT_NPZ)
    mode = "r" if mmap else None
    try:
        z = np.load(path, mmap_mode=mode)
        return {k: z[k] for k in z.files}
    except ValueError:  # 压缩存档不支持 mmap
        z = np.load(path)
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- 划分索引重建
def rebuild_split_indices(seed: int = None, test_size: float = None) -> Dict[str, np.ndarray]:
    """不加载像素、只用官方标签，重建与 cell[17] 完全相同的划分索引。

    train_test_split 的结果只取决于样本顺序、标签分布与 random_state，
    所以本函数可以精确复现 Notebook 当时的训练/验证划分（不含测试集，
    官方 test_batch 全程封存、不参与划分）。
    """
    seed = config.SEED if seed is None else seed
    test_size = config.TEST_SIZE if test_size is None else test_size
    raw_dir = config.RAW_DIR

    labels = []
    for i in range(1, 6):
        d = unpickle(raw_dir / f"data_batch_{i}")
        labels.append(np.asarray(d[b"labels"], dtype=np.int64))
        del d  # 及时释放，避免把 600MB 像素常驻内存
    y_all = np.concatenate(labels)
    idx = np.arange(y_all.shape[0])

    tr_idx, val_idx = train_test_split(idx, test_size=test_size,
                                       stratify=y_all, random_state=seed)
    return {"tr_idx": np.sort(tr_idx).astype(np.int32),
            "val_idx": np.sort(val_idx).astype(np.int32),
            "y_all": y_all}


def save_data_summary(out_dir: Path = None) -> Dict[str, str]:
    """把数据阶段的成果按模块落盘。

    优先读取现有 data_split.npz（若还在）；若已被删除，则从官方原始数据
    重建划分索引（轻量，只存索引与统计，不落盘几百 MB 的像素数组）。
    """
    out_dir = Path(out_dir or config.ARTIFACT_DATA)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    if config.SPLIT_NPZ.exists():
        source = "data_split.npz（直接读取）"
        split = load_split()
        n_tr, n_val, n_test = (int(split["x_tr"].shape[0]),
                               int(split["x_val"].shape[0]),
                               int(split["x_test"].shape[0]))
        seg_counts = {seg: dict(zip(*[a.tolist() for a in np.unique(np.asarray(split[k]), return_counts=True)]))
                      for seg, k in (("train", "y_tr"), ("val", "y_val"), ("test", "y_test"))}
        rows = [{"segment": seg, "label": int(lb), "class_name": config.CLASS_NAMES[int(lb)], "count": int(c)}
                for seg, d in seg_counts.items() for lb, c in d.items()]
    else:
        source = "由原始 CIFAR-10 + SEED 重建索引（data_split.npz 已删除）"
        r = rebuild_split_indices()
        y_all = r["y_all"]
        n_tr, n_val = int(len(r["tr_idx"])), int(len(r["val_idx"]))
        n_test = 10000
        segs = {"train": r["tr_idx"], "val": r["val_idx"]}
        rows = []
        for seg, idxs in segs.items():
            labels, counts = np.unique(y_all[idxs], return_counts=True)
            rows += [{"segment": seg, "label": int(lb), "class_name": config.CLASS_NAMES[int(lb)],
                      "count": int(c)} for lb, c in zip(labels, counts)]
        labels, counts = np.unique(unpickle(config.RAW_DIR / "test_batch")[b"labels"], return_counts=True)
        rows += [{"segment": "test", "label": int(lb), "class_name": config.CLASS_NAMES[int(lb)],
                  "count": int(c)} for lb, c in zip(labels, counts)]

        p_idx = out_dir / "split_indices.npz"
        np.savez_compressed(p_idx, tr_idx=r["tr_idx"], val_idx=r["val_idx"])
        written[p_idx.name] = str(p_idx)

    summary = {
        "source": source,
        "source_file": config.SPLIT_NPZ.name,
        "source_file_exists": config.SPLIT_NPZ.exists(),
        "seed": config.SEED,
        "test_size": config.TEST_SIZE,
        "stratify": True,
        "split_rule": "train_test_split(x_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)，官方 test_batch 全程封存",
        "n_train": n_tr,
        "n_val": n_val,
        "n_test": n_test,
        "feature_dim": config.FLAT_DIM,
        "preprocess": "astype(float32) / 255.0 → [0,1]，再 reshape(N, 3072)",
        "raw_dir_exists": config.RAW_DIR.exists(),
    }
    p_json = out_dir / "split_summary.json"
    p_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    written[p_json.name] = str(p_json)

    p_csv = out_dir / "class_distribution.csv"
    with open(p_csv, "w", newline="", encoding="utf-8-sig") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=["segment", "label", "class_name", "count"])
        w.writeheader()
        w.writerows(rows)
    written[p_csv.name] = str(p_csv)

    return written
