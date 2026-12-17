# MovieMind · 基于图对比学习与兴趣感知重排序的个性化电影推荐

课程大作业项目原型。图编码用 LightGCN，对比学习用 XSimGCL 的表示扰动方案，
在其上加入电影类型兴趣辅助分支构成 **IG-XRec**，最后用流行度感知重排序在准确率与长尾曝光之间做权衡。

> 本机无 NVIDIA GPU，全部训练在 CPU 上完成。

---

## 安装与启动（Windows，Python 3.13）

在项目根目录运行。CPU 版 PyTorch 从官方索引安装。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

如从提交代码包解压，先从 GroupLens 获取 MovieLens 1M。代码包通过下列步骤重建数据映射，正式权重已随包提供。

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest https://files.grouplens.org/datasets/movielens/ml-1m.zip -OutFile data/raw/ml-1m.zip
Expand-Archive -LiteralPath data/raw/ml-1m.zip -DestinationPath data/raw
.\.venv\Scripts\python.exe -m data.prepare
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.evaluate --tag 2024
.\.venv\Scripts\python.exe -m streamlit run app.py
```

打开 http://localhost:8501。海报从外部图片地址加载，网络不可用时页面会显示片名字母。数据来源与使用条件见 [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) 及数据自带 README。

## 从头重训与生成实验产物

```powershell
# 1) 训练（顺序执行；已有 checkpoints 可跳过）
.\.venv\Scripts\python.exe -m training.train --model bpr_mf   --tag 2024
.\.venv\Scripts\python.exe -m training.train --model lightgcn --tag 2024
.\.venv\Scripts\python.exe -m training.train --model xsim_gcl --tag 2024 --epochs 40
.\.venv\Scripts\python.exe -m training.train --model ig_xrec  --tag 2024 --epochs 40

# 2) 统一评估 + 重排序 α 网格 → results/metrics.csv
.\.venv\Scripts\python.exe -m evaluation.evaluate --tag 2024

# 3) 生成图表与重排序结果表
.\.venv\Scripts\python.exe -m evaluation.make_charts
.\.venv\Scripts\python.exe -m evaluation.ablation --kind alpha

# 4) 类型兴趣分支消融（CPU 耗时较长）
.\.venv\Scripts\python.exe -m evaluation.ablation --kind intent --lambdas 0.05,0,0.01,0.2 --epochs 40

# 5) 可复跑的 XSimGCL 配置预筛，仅看前两轮验证集
.\.venv\Scripts\python.exe -m evaluation.screen_xsim_config

# 6) 启动 UI
.\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器打开 http://localhost:8501 。

---

## 目录

```text
MovieMind/
├── app.py                        Streamlit 主入口（st.navigation 分组导航）
├── configs/base.yaml             超参与数据设置（seed=2024）
├── data/
│   ├── raw/ml-1m/                原始数据
│   ├── processed/ml1m/           meta.json / data.npz / items.csv / users.csv
│   └── prepare.py                预处理脚本（协调者维护）
├── models/
│   ├── bpr_mf.py  lightgcn.py  xsim_gcl.py  ig_xrec.py  intent_branch.py
│   └── propagate.py              稀疏/稠密邻接统一传播
├── training/
│   ├── train.py  sampler.py  losses.py  early_stopping.py  data.py
├── evaluation/
│   ├── metrics.py                统一 evaluate_model（全排序）
│   ├── evaluate.py               汇总 → results/metrics.csv
│   └── ablation.py               λ_intent 网格、α 网格汇总
├── recommender/reranker.py       s′ = s − α·log(1+pop)
├── services/
│   ├── recommendation_service.py UI 唯一依赖的推荐接口
│   └── data_service.py           UI 侧只读数据访问
├── ui/
│   ├── theme.py  components.py  state.py
│   └── views/  home / preferences / recommend / detail / explain / experiments
├── checkpoints/                  模型权重 + 配置 + 指标
├── results/
│   ├── metrics.csv               主结果表（含 seed、n_seeds 列）
│   ├── runs/                     每个模型的完整 run 元信息
│   ├── logs/                     逐 epoch 训练日志 (jsonl)
│   └── ablation_*.csv
└── tests/                        test_data.py / test_metrics.py
```

---

## 数据与划分

- MovieLens 1M，评分 ≥ 4 视为正向交互。
- 过滤正向交互 < 5 的用户与电影。
- 按用户时间 leave-one-out：最后一条 = test，倒二 = val，其余 = train。
- **测试集 / 验证集不参与**图构建、流行度统计、类型偏好聚合、负采样、训练。

规模：6,034 用户 / 3,125 电影 / 562,308 训练交互 / 密度 2.98%。

## 模型

| 模型 | 说明 |
|---|---|
| Popularity | 训练集交互次数排序，非个性化基线 |
| BPR-MF | 用户/物品潜向量 + BPR 损失 |
| LightGCN | 对称归一化邻接多层传播，层表示均值 |
| XSimGCL（课程适配） | LightGCN + 输入嵌入扰动 + 干净与扰动视图间的 InfoNCE |
| IG-XRec | XSimGCL + 类型兴趣辅助分支（类型多热 → 投影 → 与协同用户表示对齐） |
| + Rerank | 先按相关性选最多 100 部未看电影，再按 s′ = s − α·log(1+pop)，α ∈ {0, 0.05, 0.1, 0.2} |

## 评估

所有模型共用 `evaluation/metrics.py::evaluate_model`，同一测试集和排除规则（验证排除训练已见，测试排除训练和验证已见）。
全排序 Recall/NDCG/Precision@10,20 + Coverage@10,20 + AvgPopularity@10,20 + TailCoverage@10,20。
长尾定义：train 流行度 ≤ 80 分位。

## 诚实性说明

- **单种子**（seed = 2024）。`metrics.csv` 含 `seed`、`n_seeds` 列；报告与 UI 均标注"单种子结果，未提供标准差"。
- 训练曲线、指标数字全部读自 `results/logs/` 与 `results/metrics.csv`，无手工填值。
- IG-XRec 的类型分支若未带来提升，将如实报告负结果。
- 电影海报按 MovieLens 原始 movie_id 匹配 [ml1m-images](https://github.com/antonsteenvoorden/ml1m-images) 中的 IMDb 图片链接。缺图或图片加载失败时显示片名字母。

## 相对计划书的 CPU 适配偏离

| 项 | 计划书 | 本项目 | 原因 |
|---|---|---|---|
| 硬件 | RTX 4060/4070 | CPU only | 本机无 NVIDIA GPU |
| batch_size | 2048 | 4096 | 稠密传播下步数减半，100 epoch 仍有约 1.37 万次更新 |
| 邻接 | 稀疏 | 稠密（335 MB） | 实测稠密 mm 比稀疏快约 4× |
| 对比损失 batch | 全 batch | batch 内子采样 1024 | InfoNCE 为 O(B²)，CPU 上是主要瓶颈；1024 个负样本仍有效 |
| 随机种子 | 建议 ≥ 3 | 1（seed=2024） | CPU 时间预算 |

## 文献与实现口径

- XSimGCL 的参考实现采用逐层扰动和跨层对比；本项目以输入嵌入扰动、干净与扰动双路传播实现课程适配。[原论文](https://doi.org/10.1109/TKDE.2023.3288135)
- IHGCL 启发类型兴趣辅助表示；项目实现电影类型画像与协同用户表示的对齐。[作者仓库](https://github.com/wangyu0627/IHGCL)
- TIDE 用时间信号区分物品质量与动态从众。MovieMind 使用基于训练累计交互的静态 Top-100 重排，TIDE 用作流行度偏差研究背景，未纳入实测基线。[原论文](https://doi.org/10.1109/TKDE.2022.3218994)

## TIDE 文献引出的流行度曝光审计

固定正式权重和 Top-100 规则，对 IG-XRec、XSimGCL 重算四个 α 下的长尾、准确率与训练五星代理组曝光。代理只从训练正反馈构建，结果为描述性比较。输出含验证集和测试集，共 16 行。

    python -m evaluation.audit_popularity_exposure
    python -m evaluation.plot_popularity_audit

结果位于 results/popularity_exposure_audit.csv，图位于 assets/result_charts/。

## IG-XRec 传播深度对照

使用 `python -m evaluation.ablation_depth` 运行 1、2、3 层对照。复用正式 2 层权重，其余配置固定为 seed 2024，最多 40 轮，早停耐心为 10。各组结束后更新 `results/ablation_depth.csv`，全部完成后生成 `results/ablation_depth.md`。层数由验证集 NDCG@20 比较。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

`test_data.py` 校验数据规模、无泄漏、邻接对称归一化与重建一致性；
`test_metrics.py` 用可手算的小样例校验 Recall/NDCG/Precision/Coverage/尾部分布。
