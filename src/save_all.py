# -*- coding: utf-8 -*-
"""一键按模块保存「当前代码跑出来的数据」。

运行方式（在仓库根目录执行，两种都行）：
    python -m src.save_all
    python src/save_all.py

它只**读取** Notebook 已产出的文件（data_split.npz / gs_*.pkl / final_model.joblib /
cnn_best.pt / experiments/experiment_log.csv），不会重新训练、不会修改任何原始文件，
把结果按模块分类写到 src/artifacts/ 下：

    src/artifacts/
    ├── data/       划分摘要、类别分布
    ├── features/   scaler / PCA 参数、各主成分解释方差
    ├── models/     模型登记表、CNN 结构与权重张量清单
    ├── metrics/    指标汇总（去重）、LR/RF 交叉验证全量明细
    └── manifest.json  本次保存的清单（大小、来源、时间）
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# 允许 `python src/save_all.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


def _section(title: str) -> None:
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def collect(modules: dict, out: dict, errors: dict) -> None:
    for label, fn in modules.items():
        _section(label)
        t0 = time.time()
        try:
            written = fn()
            for name, path in written.items():
                p = Path(path)
                out[name] = {
                    "path": str(p.relative_to(config.PROJECT_ROOT)),
                    "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else None,
                    "module": label,
                }
                print(f"  ✔ {name:<30s} {out[name]['size_kb']:>9} KB")
            print(f"  用时 {time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            errors[label] = f"{type(e).__name__}: {e}"
            print(f"  ✘ 失败: {errors[label]}")
            traceback.print_exc()


def main() -> int:
    config.ensure_artifact_dirs()

    from src import data_processing, evaluate, features, models

    written: dict = {}
    errors: dict = {}

    # 每个阶段产出的文件都落到各自模块的子目录
    collect({
        "data_processing（数据处理）": data_processing.save_data_summary,
        "features（特征工程）": features.save_feature_summary,
        "models（模型）": models.save_model_summary,
        "evaluate（评估·实验记录与CV明细）": evaluate.save_metrics_summary,
        "evaluate（评估·CNN测试集指标）": evaluate.save_cnn_test_metrics,
    }, written, errors)

    # ---------------- 清单 ----------------
    _section("生成清单 manifest.json")
    manifest = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(config.PROJECT_ROOT),
        "seed": config.SEED,
        "python": sys.version.split()[0],
        "note": "只读取 Notebook 已产出的文件，未重新训练、未修改任何原始文件",
        "source_files": {
            p.name: {"exists": p.exists(),
                     "size_mb": round(p.stat().st_size / 1024 / 1024, 1) if p.exists() else None}
            for p in (config.SPLIT_NPZ, config.GS_LR_PKL, config.GS_RF_PKL,
                      config.FINAL_MODEL, config.CNN_WEIGHTS, config.EXPERIMENT_LOG)
        },
        "artifacts": written,
        "errors": errors,
    }
    p = config.ARTIFACT_DIR / "manifest.json"
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  ✔ {p}")

    print("\n共保存 %d 个产物文件，%d 个模块失败。" % (len(written), len(errors)))
    if errors:
        for k, v in errors.items():
            print(f"  - {k}: {v}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
