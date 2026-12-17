# MovieMind 内部接口契约（所有 agent 必须遵守）

项目根目录（Windows，含中文路径，所有脚本用绝对路径 + UTF-8）：

```
D:\HuaweiMoveData\Users\CGMS2\Desktop\本科\大三上\深度学习\大作业项目\MovieMind
```

Python 解释器：`D:/anaconda/python.exe`（Python 3.13，torch 2.11.0+cpu，**无 GPU**，全部 CPU 训练）
已安装：pandas numpy scipy scikit-learn streamlit plotly pyyaml matplotlib tqdm Pillow

## 已完成的预处理产物（data/processed/ml1m/，勿修改）

`meta.json`
```json
{"n_users": 6034, "n_items": 3125, "n_train": 562308, "n_val": 6034, "n_test": 6034,
 "density": 0.0298, "rating_threshold": 4, "min_user_positives": 5,
 "min_item_positives": 5, "genres": [...18 个类型...], "split": "leave_one_out_time"}
```

`data.npz` 键：
- `train_idx` / `val_idx` / `test_idx`：int64 (N,2)，列 = [user_idx, item_idx]
- `norm_adj_data` / `norm_adj_indices` / `norm_adj_indptr` / `norm_adj_shape`：对称归一化邻接（用户+物品，大小 (n_users+n_items)²）的 CSR 分量
- `genre_mat`：float32 (n_items, 18) 类型多热
- `pop`：int64 (n_items) **训练集**交互次数

`items.csv` 列：`item_idx, movie_id, title, year, genres, pop_train`
`users.csv` 列：`user_idx, user_id`

## 划分规则（必须一致，禁止泄漏）

按用户时间 leave-one-out：最后一条正向交互=test，倒二=val，其余=train。
**test/val 不得进入**：图构建、流行度统计、类型偏好聚合、负采样候选、训练。

## 模型统一接口

每个模型类（`models/*.py`）实现：
```python
class SomeModel(torch.nn.Module):
    def __init__(self, n_users: int, n_items: int, **kwargs): ...
    def forward(self) -> tuple[Tensor, Tensor]:   # (user_emb, item_emb)，已做层聚合
    def score(self, users: Tensor, items: Tensor) -> Tensor:  # 点积打分
```
训练脚本 `training/train.py` 统一负责：数据加载、BPR 采样、早停（val NDCG@20）、保存
`checkpoints/{model_name}.pt`（含 state_dict + 配置 + 该模型验证/测试指标）。

## 评估统一接口

`evaluation/metrics.py` 提供：
```python
def evaluate_model(score_fn, train_pos: list[set], targets: np.ndarray, n_items: int,
                   topk=(10, 20), exclude_seen=True, popularity: np.ndarray | None = None) -> dict
```
返回键至少包含：`recall@10, recall@20, ndcg@10, ndcg@20, precision@10, precision@20,
coverage@10, coverage@20, avg_popularity@10, tail_coverage@10, tail_coverage@20`。
- 全量排序（6034 用户 × 3125 物品，CPU 矩阵乘法即可），工具函数要防 OOM。
- 长尾定义：train 流行度位于后 80% 分位的物品（即 pop_train <= 80th percentile）。
- 所有模型必须用**同一** evaluate 函数与同一测试集。

## 推荐服务接口（UI 只依赖它）

`services/recommendation_service.py`：
```python
class RecommendationService:
    @classmethod
    def load(cls, model_name: str = "ig_xrec") -> "RecommendationService"
    def recommend(self, user_idx: int | None, genre_prefs: list[str] | None = None,
                  seen_items: list[int] | None = None, top_k: int = 10,
                  rerank_alpha: float = 0.0) -> list[dict]
    def item_detail(self, item_idx: int) -> dict
    def explain(self, user_idx: int | None, item_idx: int, genre_prefs=None) -> dict
```
`recommend` 返回每项 dict：
```json
{"item_idx": 1, "title": "...", "genres": ["Sci-Fi","Action"], "year": 1995,
 "score": 1.234, "rank_before": 3, "rank_after": 1, "reason": "你常看科幻；同类高分"}
```
冷启动（无 user_idx / 无历史）：用 genre_mat 与偏好类型做内容打分初始化。

## 文件归属（并行 agent 不得越界写）

- 训练 agent：`models/` `training/` `configs/` `checkpoints/` `results/logs/`
- 评估/图表 agent：`evaluation/` `recommender/` `services/recommendation_service.py` `results/metrics.csv` `assets/result_charts/`
- UI agent：`app.py` `ui/` `services/data_service.py` `.streamlit/config.toml` `README.md`
- 协调者（主会话）：`data/prepare.py`、本文件、最终报告

## 诚实性要求

- 不得用单次最优种子冒充稳定结果；种子不足要在报告和 UI 中写明。
- 改进模块若无效，如实报告负结果。
- 指标必须来自真实运行，禁止编造数字。若模型未训练完，UI 显示"训练中/暂无结果"，不得填假数据。
