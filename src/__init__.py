# -*- coding: utf-8 -*-
"""src 包：CIFAR-10 课程设计的分模块代码。

模块划分（与课程设计模板要求对应）：
- config            : 路径、种子、常量
- data_processing   : 数据处理（读取 / 校验 / 预处理 / 划分）
- features          : 特征工程（标准化 / PCA）
- models            : 模型（LR / RF / SimpleCNN）
- evaluate          : 评估（统一 CV、测试集评估、指标导出）
- save_all          : 一键把各模块跑出来的数据分类保存到 src/artifacts/
"""

from . import config  # noqa: F401
