"""MoE 专家并行试跑核心引擎（Flask 无关，可独立测试/脚本复用）。

语义约定（Web 页面、测试、核对脚本共用同一实现，避免口径分叉）：

* 固定门控：``logits = X @ W_gate.T + b_gate``，权重由固定种子生成，页面不可训练。
* Top-2：每个 token 取 logits 最大的两个专家；门控权重为这两个 logit 经固定温度
  softmax 后的归一化权重。这就是“不限额单机前向”使用的门控口径。
* 4 个等大专家：每个都是 ``Linear(8,16) -> ReLU -> Linear(16,8)``，各自固定种子权重，
  调度中每次派发都真实执行一次 NumPy 前向。
* 三张模拟卡：每卡每轮最多执行 ``pair_cap[c]`` 个“token-专家对”任务；
  专家权重总份数 ``total_copies ∈ {4,5,6}``：4 个专家各至少驻留 1 份，
  每卡最多驻留 2 份；规划器枚举合法驻留方案，按真实路由负载与卡上限估计瓶颈并择优，
  额外副本优先给负载最高的专家。
* 分片派发：某专家有多个副本时，它的 pair 任务在建会话时按各副本卡
  ``已分配数 / cap`` 最小的规则均衡分片到具体卡（每个任务只有一个归属卡）。
  每轮每张未暂停的卡按“卡内驻留专家轮转公平 + 每轮 cap 上限”从自己的队列取任务。
* 暂停某卡一轮：该卡本轮处理 0 个任务，其队列原样保留；恢复后只派发尚未完成的任务，
  已完成贡献绝不重算。
* 每个任务（一个 token 的一个 top-2 专家）只执行一次；某 token 的两个贡献一收齐，
  立即按门控权重合成。最终输出与 :func:`reference_forward` 的不限额单机前向一致。
"""

from __future__ import annotations

from collections import deque
from itertools import combinations, product
from dataclasses import dataclass
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------
# 固定结构常量
# ----------------------------------------------------------------------------
D_MODEL = 8          # token 特征维度（固定门控/专家网络的输入维度）
N_EXPERTS = 4        # 专家数量（等大）
HIDDEN = 16          # 专家 MLP 隐层宽度
N_CARDS = 3          # 模拟卡数量
MAX_COPIES_PER_CARD = 2
COPY_BUDGETS = (4, 5, 6)
MAX_BATCH = 64
MAX_CAP = 24

GATE_SEED = 20261205
GATE_TEMPERATURE = 1.6   # top-2 门控权重 softmax 温度（只影响权重，不影响 top-2 选择）
EXPERT_SEED_BASE = 20260101
SAMPLE_SEED = 20261205


# ----------------------------------------------------------------------------
# 固定门控与固定专家网络权重
# ----------------------------------------------------------------------------
def make_gate() -> tuple[np.ndarray, np.ndarray]:
    """生成固定门控权重（所有会话共享同一套，保证“固定门控”）。

    门控 = 固定种子的小随机残差 + 前 4 列上的正交主导分量 ``2.0*I``，
    使四个专家的门控分区稳定、可复现，同时保留一点非平凡的交叉响应。
    """
    rng = np.random.default_rng(GATE_SEED)
    w = rng.normal(0.0, 0.45, size=(N_EXPERTS, D_MODEL)).astype(np.float64)
    w[:, :N_EXPERTS] += 2.0 * np.eye(N_EXPERTS)
    b = rng.normal(0.0, 0.08, size=N_EXPERTS).astype(np.float64)
    return w, b


def make_expert_params() -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """生成 4 个结构完全相同、权重固定且互不相同的专家网络。"""
    params: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for e in range(N_EXPERTS):
        rng = np.random.default_rng(EXPERT_SEED_BASE + e * 1009)
        w1 = rng.normal(0.0, np.sqrt(1.0 / D_MODEL), size=(D_MODEL, HIDDEN))
        b1 = rng.normal(0.0, 0.08, size=HIDDEN)
        w2 = rng.normal(0.0, np.sqrt(1.0 / HIDDEN), size=(HIDDEN, D_MODEL))
        b2 = rng.normal(0.0, 0.08, size=D_MODEL)
        params.append((w1.astype(np.float64), b1.astype(np.float64),
                       w2.astype(np.float64), b2.astype(np.float64)))
    return params


def expert_forward(params: tuple[np.ndarray, ...], x: np.ndarray) -> np.ndarray:
    """单个专家的真实前向：Linear -> ReLU -> Linear。x 为 (D,) 或 (B,D)。"""
    w1, b1, w2, b2 = params
    hidden = np.maximum(x @ w1 + b1, 0.0)
    return hidden @ w2 + b2


def gate_route(
    x: np.ndarray, gate_w: np.ndarray, gate_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (logits, top2_idx(B,2), top2_softmax_weights(B,2))。

    top-2 按原始 logits 选择；门控权重在选中的两个 logit 上做带固定温度的 softmax
    （归一化到和为 1）。温度只改变权重锐度、不改变路由。该口径与单机参考前向完全一致。
    """
    logits = x @ gate_w.T + gate_b
    top2_idx = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    top2_logits = np.take_along_axis(logits, top2_idx, axis=1)
    scaled = top2_logits / GATE_TEMPERATURE
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    weights = exp / exp.sum(axis=1, keepdims=True)
    return logits, top2_idx.astype(np.int64), weights.astype(np.float64)


def reference_forward(
    x: np.ndarray,
    gate_w: np.ndarray,
    gate_b: np.ndarray,
    expert_params: list[tuple[np.ndarray, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """不限额单机前向：所有 top-2 贡献立刻算完并按门控权重合成。

    返回 (Y, logits, top2_idx, weights)。这是分布式试跑必须对齐的基准。
    """
    logits, top2_idx, weights = gate_route(x, gate_w, gate_b)
    y = np.zeros_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        for r in range(2):
            e = int(top2_idx[i, r])
            out = expert_forward(expert_params[e], x[i])
            # 与引擎收齐两个贡献后的累加顺序保持一致（rank0 然后 rank1）。
            y[i] += float(weights[i, r]) * out
    return y, logits, top2_idx, weights


# ----------------------------------------------------------------------------
# 内置样例（围绕固定门控各行构造，倾斜样例可稳定地把多数 token 推向专家 0）
# ----------------------------------------------------------------------------
def _cluster(
    direction: np.ndarray, count: int, scale: float, noise: float, rng: np.random.Generator
) -> np.ndarray:
    v = direction / np.linalg.norm(direction)
    return scale * v[None, :] + rng.normal(0.0, noise, size=(count, D_MODEL))


def build_samples(gate_w: np.ndarray | None = None) -> dict[str, dict[str, Any]]:
    """返回内置样例 {id: {name, description, count, features}}。"""
    gw = gate_w if gate_w is not None else make_gate()[0]
    rng = np.random.default_rng(SAMPLE_SEED)

    # 倾斜样例：24 个 token 中 18 个紧贴门控第 0 行方向（强倾斜到 E0），
    # 其余 6 个分别偏向 E1/E2/E3（各 2 个），保证 top-2 仍覆盖多个专家。
    skewed_parts = [_cluster(gw[0], 18, 2.6, 0.32, rng)]
    for e in (1, 2, 3):
        skewed_parts.append(_cluster(gw[e], 2, 2.8, 0.30, rng))
    skewed = np.vstack(skewed_parts)
    skewed = skewed[rng.permutation(skewed.shape[0])]

    # 均衡样例：4 个专家方向各 6 个 token。
    balanced_parts = [_cluster(gw[e], 6, 2.8, 0.38, rng) for e in range(N_EXPERTS)]
    balanced = np.vstack(balanced_parts)
    balanced = balanced[rng.permutation(balanced.shape[0])]

    # 迷你样例：每方向 2 个，共 8 个，便于手工逐轮观察。
    mini_parts = [_cluster(gw[e], 2, 2.8, 0.32, rng) for e in range(N_EXPERTS)]
    mini = np.vstack(mini_parts)
    mini = mini[rng.permutation(mini.shape[0])]

    def _pack(arr: np.ndarray, name: str, desc: str) -> dict[str, Any]:
        return {
            "id": "",
            "name": name,
            "description": desc,
            "count": int(arr.shape[0]),
            "features": np.round(arr, 6).tolist(),
        }

    samples = {
        "skewed": _pack(
            skewed, "倾斜输入样例（24 token）",
            "18/24 个 token 强门控偏向专家 0：热点专家 pair 最多，可观察其他卡空闲与加副本收益。",
        ),
        "balanced": _pack(
            balanced, "均衡输入样例（24 token）",
            "四个专家方向各 6 个 token，负载接近均衡，作为倾斜场景的对照。",
        ),
        "mini": _pack(
            mini, "迷你样例（8 token）",
            "每个专家方向 2 个 token，适合逐轮手动推进与暂停恢复演练。",
        ),
    }
    for sid, meta in samples.items():
        meta["id"] = sid
    return samples


# ----------------------------------------------------------------------------
# 配置校验
# ----------------------------------------------------------------------------
class ConfigError(ValueError):
    """页面输入不合法。"""


def validate_features(features: Any) -> np.ndarray:
    if isinstance(features, np.ndarray):
        x = features.astype(np.float64, copy=True)
        if x.ndim != 2:
            raise ConfigError("token 特征必须是二维数组（B × 8）")
        if x.shape[1] != D_MODEL:
            raise ConfigError(
                f"特征维度为 {x.shape[1]}，当前固定门控要求每行 {D_MODEL} 个数值"
            )
    else:
        if not isinstance(features, list) or not features:
            raise ConfigError("token 特征必须是非空二维数组，例如 [[0.1, ...], ...]")
        rows: list[list[float]] = []
        for i, row in enumerate(features):
            if not isinstance(row, (list, tuple)):
                raise ConfigError(f"第 {i + 1} 行不是特征数组")
            if len(row) != D_MODEL:
                raise ConfigError(
                    f"第 {i + 1} 行维度为 {len(row)}，当前固定门控要求每行 {D_MODEL} 个数值"
                )
            try:
                rows.append([float(v) for v in row])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"第 {i + 1} 行包含非数值内容") from exc
        x = np.asarray(rows, dtype=np.float64)
    if x.shape[0] == 0:
        raise ConfigError("token 批次不能为空")
    if x.shape[0] > MAX_BATCH:
        raise ConfigError(f"单批最多 {MAX_BATCH} 个 token，当前 {x.shape[0]} 个")
    if not np.isfinite(x).all():
        raise ConfigError("特征中存在 NaN 或无穷大数值")
    return x


def validate_caps(caps: Any) -> list[int]:
    if not isinstance(caps, list) or len(caps) != N_CARDS:
        raise ConfigError("必须为三张卡分别设置每轮 token-专家对数上限")
    out: list[int] = []
    for c, v in enumerate(caps):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"卡 {c} 的上限必须是整数")
        if float(v) != int(v):
            raise ConfigError(f"卡 {c} 的上限必须是整数")
        iv = int(v)
        if not (1 <= iv <= MAX_CAP):
            raise ConfigError(f"卡 {c} 的每轮 pair 上限需在 1~{MAX_CAP} 之间")
        out.append(iv)
    return out


def validate_copies(total: Any) -> int:
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        raise ConfigError("专家权重总份数必须是 4、5 或 6")
    if float(total) != int(total) or int(total) not in COPY_BUDGETS:
        raise ConfigError("专家权重总份数只能是 4、5 或 6（4 个专家各至少 1 份，每卡最多 2 份）")
    return int(total)


# ----------------------------------------------------------------------------
# 副本分片与放置规划
# ----------------------------------------------------------------------------
def plan_task_homes(
    load: list[int],
    card_experts: dict[int, list[int]] | tuple[tuple[int, ...], ...],
    caps: list[int],
) -> tuple[dict[tuple[int, int], int], dict[int, list[int]], list[int]]:
    """把每个专家的 pair 任务分配到它的副本卡（规划代理与引擎共用）。

    分配顺序（确定性的水位填充）：
      1. 只有一个副本的专家，其全部任务强制落在该卡（先计入卡负载）；
      2. 有多个副本的专家按负载降序处理，每个任务分给“当前 已分配数/cap 最小”的
         可驻留卡（平局取卡号小），从而用灵活副本把各卡工作量补到相对均衡。

    返回 ``(alloc[(e,c)]=任务数, seq_by_expert[e]=逐任务归属卡序列, card_work)``。
    """
    ce = {c: list(card_experts[c]) for c in range(N_CARDS)}
    cards_of_e = {e: [c for c in range(N_CARDS) if e in ce[c]] for e in range(N_EXPERTS)}
    assigned = [0] * N_CARDS
    alloc: dict[tuple[int, int], int] = {}
    seq_by_e: dict[int, list[int]] = {e: [] for e in range(N_EXPERTS)}

    forced = [e for e in range(N_EXPERTS) if len(cards_of_e[e]) == 1]
    flex = sorted(
        (e for e in range(N_EXPERTS) if len(cards_of_e[e]) > 1),
        key=lambda e: (-load[e], e),
    )
    for e in forced + flex:
        replica_cards = cards_of_e[e]
        for _ in range(load[e]):
            c = min(replica_cards, key=lambda cc: (assigned[cc] / caps[cc], cc))
            assigned[c] += 1
            alloc[(e, c)] = alloc.get((e, c), 0) + 1
            seq_by_e[e].append(c)
    return alloc, seq_by_e, assigned


def _placement_proxy(
    card_experts: tuple[tuple[int, ...], ...] | dict[int, list[int]],
    load: list[int],
    caps: list[int],
) -> tuple[int, float, float]:
    """枚举方案的调度代价代理：全局均衡归属后各卡工作量 -> 瓶颈轮数/利用率。"""
    _alloc, _seq, work = plan_task_homes(load, card_experts, caps)
    proxy_rounds = max((work[c] + caps[c] - 1) // caps[c] for c in range(N_CARDS))
    utils = [work[c] / caps[c] for c in range(N_CARDS)]
    return proxy_rounds, max(utils), sum(u * u for u in utils)


def plan_placement(load: list[int] | np.ndarray, caps: list[int], total_copies: int) -> list[dict[str, int]]:
    """枚举合法驻留方案并按负载/卡上限的瓶颈代理择优（确定性）。

    硬约束：每个专家至少 1 份；每卡 0~2 份；总份数恰为 ``total_copies``；
    同一专家在同一张卡上至多一份（重复副本分布在不同卡上才有并行意义）。

    枚举每张卡可选的专家子集（大小 0/1/2），过滤总份数与专家覆盖约束，
    用 :func:`_placement_proxy` 评分；平局依次比较最大利用率、利用率平方和、
    方案的字典序，结果可复现。返回 ``[{"copy_id", "expert", "card"}, ...]``，
    copy_id 按 卡→专家 顺序编号。
    """
    load_list = [int(v) for v in load]
    if len(load_list) != N_EXPERTS:
        raise ConfigError("负载必须覆盖 4 个专家")
    total_copies = validate_copies(total_copies)
    caps = validate_caps(caps)

    subset_options: dict[int, list[tuple[int, ...]]] = {
        k: [tuple(combo) for combo in combinations(range(N_EXPERTS), k)]
        for k in (0, 1, 2)
    }

    best_key: tuple[Any, ...] | None = None
    best_subs: tuple[tuple[int, ...], ...] | None = None
    for sizes in product((0, 1, 2), repeat=N_CARDS):
        if sum(sizes) != total_copies:
            continue
        option_lists = [subset_options[k] for k in sizes]
        for subs in product(*option_lists):
            covered = {e for sub in subs for e in sub}
            if len(covered) != N_EXPERTS:
                continue
            rounds_p, max_util, sum_sq = _placement_proxy(subs, load_list, caps)
            key = (rounds_p, round(max_util, 9), round(sum_sq, 9), subs)
            if best_key is None or key < best_key:
                best_key = key
                best_subs = subs

    assert best_subs is not None, "未找到满足约束的驻留方案"
    copies: list[dict[str, int]] = []
    copy_id = 0
    for c in range(N_CARDS):
        for e in sorted(best_subs[c]):
            copies.append({"copy_id": copy_id, "expert": e, "card": c})
            copy_id += 1
    assert len(copies) == total_copies
    for c in range(N_CARDS):
        assert len(best_subs[c]) <= MAX_COPIES_PER_CARD
    assert len({cp["expert"] for cp in copies}) == N_EXPERTS
    return copies


# ----------------------------------------------------------------------------
# 任务与引擎
# ----------------------------------------------------------------------------
@dataclass
class Task:
    id: int
    token: int
    expert: int
    rank: int          # 0 = top1，1 = top2（与门控权重列对应）
    weight: float
    home_card: int     # 分片后唯一归属卡
    done: bool = False
    card: int | None = None
    round: int | None = None
    out_norm: float = 0.0


class EngineFinished(RuntimeError):
    """所有贡献已经派发完成后又调用 step。"""


class MoEEngine:
    """分轮派发的 MoE 试跑引擎（有状态，一个会话一个实例）。"""

    def __init__(
        self,
        features: Any,
        pair_caps: list[int],
        total_copies: int,
        gate: tuple[np.ndarray, np.ndarray] | None = None,
        expert_params: list[tuple[np.ndarray, ...]] | None = None,
    ) -> None:
        self.x = validate_features(features)
        self.b = int(self.x.shape[0])
        self.caps = validate_caps(pair_caps)
        self.total_copies = validate_copies(total_copies)

        self.gate_w, self.gate_b = gate if gate is not None else make_gate()
        self.expert_params = expert_params if expert_params is not None else make_expert_params()

        self.logits, self.top2, self.weights = gate_route(self.x, self.gate_w, self.gate_b)
        self.load = np.bincount(self.top2.reshape(-1), minlength=N_EXPERTS).astype(int).tolist()
        self.top1_counts = np.bincount(self.top2[:, 0], minlength=N_EXPERTS).astype(int).tolist()

        self.copies = plan_placement(self.load, self.caps, self.total_copies)
        self.card_experts: dict[int, list[int]] = {
            c: sorted(cp["expert"] for cp in self.copies if cp["card"] == c)
            for c in range(N_CARDS)
        }
        self.card_copy_count = {c: len(self.card_experts[c]) for c in range(N_CARDS)}

        # 每个 (卡, 专家) 一条待办队列；任务按全局均衡归属规则落到唯一卡。
        self.card_queues: dict[tuple[int, int], deque[int]] = {
            (c, e): deque() for c in range(N_CARDS) for e in self.card_experts[c]
        }

        # 每个 token 的两个贡献槽（按 top2 rank 固定）。
        self.contrib: list[list[dict[str, Any] | None]] = [[None, None] for _ in range(self.b)]
        self.token_done = [False] * self.b
        self.y = np.zeros_like(self.x, dtype=np.float64)

        # 先按 token/rank 顺序建任务，再用与规划代理相同的水位填充规则定归属卡。
        self.tasks: list[Task] = []
        tasks_by_expert: dict[int, list[Task]] = {e: [] for e in range(N_EXPERTS)}
        for i in range(self.b):
            for rank in range(2):
                e = int(self.top2[i, rank])
                tid = len(self.tasks)
                task = Task(
                    id=tid, token=i, expert=e, rank=rank,
                    weight=float(self.weights[i, rank]), home_card=-1,
                )
                self.tasks.append(task)
                tasks_by_expert[e].append(task)

        _alloc, home_seq, _card_work = plan_task_homes(self.load, self.card_experts, self.caps)
        self.home_seq = home_seq
        for e in range(N_EXPERTS):
            for task, home in zip(tasks_by_expert[e], home_seq[e]):
                task.home_card = home
        # 按任务 id 顺序入各卡队列，保证轮次内取任务顺序确定。
        for task in self.tasks:
            self.card_queues[(task.home_card, task.expert)].append(task.id)

        self.round_no = 0
        self.rounds: list[dict[str, Any]] = []
        self.executed_ids: list[int] = []
        self.card_totals = [0, 0, 0]
        self._rr_pointer = [0, 0, 0]
        self._ref_y: np.ndarray | None = None
        self.final_diff: float | None = None

    # -- 状态 ----------------------------------------------------------------
    @property
    def total_tasks(self) -> int:
        return 2 * self.b

    @property
    def done(self) -> bool:
        return len(self.executed_ids) == self.total_tasks

    def reference_output(self) -> np.ndarray:
        if self._ref_y is None:
            self._ref_y, _, _, _ = reference_forward(
                self.x, self.gate_w, self.gate_b, self.expert_params
            )
        return self._ref_y

    def max_abs_diff(self) -> float:
        return float(np.max(np.abs(self.y - self.reference_output())))

    def queue_lengths(self) -> dict[int, int]:
        """每张卡当前尚未完成的任务数（用于展示/核对）。"""
        out = [0, 0, 0]
        for (c, _e), q in self.card_queues.items():
            out[c] += len(q)
        return {c: out[c] for c in range(N_CARDS)}

    # -- 调度 ----------------------------------------------------------------
    def _pick_task(self, card: int) -> tuple[int | None, int | None]:
        """卡内轮转挑选一个待办任务：从轮转指针起找第一个队列非空的驻留专家。"""
        experts = self.card_experts[card]
        n = len(experts)
        start = self._rr_pointer[card] % n
        for step_i in range(n):
            idx = (start + step_i) % n
            e = experts[idx]
            q = self.card_queues[(card, e)]
            if q:
                return q[0], idx
        return None, None

    def step(self, paused_card: int | None = None) -> dict[str, Any]:
        """推进恰好一轮。``paused_card`` 为 0/1/2 时该卡本轮不执行任何任务。"""
        if self.done:
            raise EngineFinished("全部 token-专家贡献均已完成，无需再推进")
        if paused_card is not None and (
            not isinstance(paused_card, int) or isinstance(paused_card, bool)
            or not 0 <= paused_card < N_CARDS
        ):
            raise ConfigError("暂停卡编号必须是 0、1 或 2")

        self.round_no += 1
        rno = self.round_no
        card_reports: list[dict[str, Any]] = []
        newly_done: list[int] = []

        for c in range(N_CARDS):
            experts_on_card = self.card_experts[c]
            if paused_card == c:
                card_reports.append({
                    "card": c, "cap": self.caps[c], "processed": 0,
                    "paused": True,
                    "remaining": self.queue_lengths()[c],
                    "per_expert": {str(e): 0 for e in experts_on_card},
                    "tasks": [],
                })
                continue

            cap = self.caps[c]
            processed = 0
            per_expert = {str(e): 0 for e in experts_on_card}
            task_records: list[dict[str, Any]] = []

            for _slot in range(cap):
                tid, idx = self._pick_task(c)
                if tid is None or idx is None:
                    break
                e = experts_on_card[idx]
                q = self.card_queues[(c, e)]
                assert q[0] == tid
                q.popleft()
                self._rr_pointer[c] = (idx + 1) % len(experts_on_card)

                task = self.tasks[tid]
                assert task.home_card == c
                vec = expert_forward(self.expert_params[task.expert], self.x[task.token])
                norm = float(np.linalg.norm(vec))

                task.done = True
                task.card = c
                task.round = rno
                task.out_norm = norm
                self.executed_ids.append(tid)
                self.card_totals[c] += 1
                processed += 1
                per_expert[str(task.expert)] += 1

                self.contrib[task.token][task.rank] = {
                    "expert": task.expert,
                    "weight": task.weight,
                    "card": c,
                    "round": rno,
                    "out_norm": norm,
                    "vec": vec,  # 真实专家输出；仅引擎内合成用，不直接序列化
                }
                task_records.append({
                    "task_id": tid,
                    "token": task.token,
                    "expert": task.expert,
                    "rank": task.rank,
                    "weight": round(task.weight, 6),
                    "card": c,
                    "round": rno,
                    "out_norm": round(norm, 6),
                })

                # 该 token 的两个贡献收齐 -> 立即按门控权重合成（累加顺序与单机参考一致）。
                slots = self.contrib[task.token]
                if slots[0] is not None and slots[1] is not None and not self.token_done[task.token]:
                    y_i = np.zeros(D_MODEL, dtype=np.float64)
                    for rank in range(2):
                        slot = slots[rank]
                        assert slot is not None
                        # 直接复用已算出的贡献向量：每个任务只执行一次专家网络。
                        y_i += slot["weight"] * slot["vec"]
                    self.y[task.token] = y_i
                    self.token_done[task.token] = True
                    newly_done.append(task.token)

            card_reports.append({
                "card": c, "cap": cap, "processed": processed,
                "paused": False, "remaining": self.queue_lengths()[c],
                "per_expert": per_expert, "tasks": task_records,
            })

        if self.done:
            self.final_diff = self.max_abs_diff()

        report = {
            "round": rno,
            "paused_card": paused_card,
            "cards": card_reports,
            "processed": sum(cr["processed"] for cr in card_reports),
            "cumulative_done": len(self.executed_ids),
            "total_tasks": self.total_tasks,
            "newly_completed_tokens": newly_done,
            "completed_tokens": sum(self.token_done),
            "done": self.done,
        }
        self.rounds.append(report)
        return report

    def run_all(self) -> MoEEngine:
        """不暂停，连续推进到整批完成。"""
        while not self.done:
            self.step()
        return self

    # -- 序列化 --------------------------------------------------------------
    def to_dict(self, whatif: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        executed = len(self.executed_ids)
        unique = len(set(self.executed_ids))
        tokens = []
        for i in range(self.b):
            slots = self.contrib[i]
            tokens.append({
                "index": i,
                "top2": [int(self.top2[i, 0]), int(self.top2[i, 1])],
                "weights": [round(float(self.weights[i, 0]), 6),
                            round(float(self.weights[i, 1]), 6)],
                "slots": [
                    None if slots[r] is None else {
                        "expert": slots[r]["expert"],
                        "weight": round(slots[r]["weight"], 6),
                        "card": slots[r]["card"],
                        "round": slots[r]["round"],
                        "out_norm": round(slots[r]["out_norm"], 6),
                    }
                    for r in range(2)
                ],
                "done": self.token_done[i],
                "output": [round(float(v), 6) for v in self.y[i]] if self.token_done[i] else None,
            })
        return {
            "b": self.b,
            "dim": D_MODEL,
            "features": [[round(float(v), 6) for v in row] for row in self.x],
            "pair_caps": self.caps,
            "total_copies": self.total_copies,
            "n_experts": N_EXPERTS,
            "n_cards": N_CARDS,
            "gate_temperature": GATE_TEMPERATURE,
            "expert_arch": {
                "input": D_MODEL, "hidden": HIDDEN, "output": D_MODEL,
                "activation": "relu",
                "params_per_expert": D_MODEL * HIDDEN + HIDDEN + HIDDEN * D_MODEL + D_MODEL,
            },
            "routing": {
                "logits": [[round(float(v), 4) for v in row] for row in self.logits],
                "top2": self.top2.tolist(),
                "weights": [[round(float(v), 4) for v in row] for row in self.weights],
                "load": self.load,
                "top1_counts": self.top1_counts,
            },
            "placement": self.copies,
            "card_experts": {str(c): self.card_experts[c] for c in range(N_CARDS)},
            "card_copy_count": self.card_copy_count,
            "home_shards": {
                str(e): {str(c): self.home_seq[e].count(c) for c in range(N_CARDS)
                         if c in self.home_seq[e]}
                for e in range(N_EXPERTS)
            },
            "round_no": self.round_no,
            "done": self.done,
            "rounds": self.rounds,
            "tokens": tokens,
            "card_totals": self.card_totals,
            "queue_lengths": self.queue_lengths(),
            "integrity": {
                "total_tasks": self.total_tasks,
                "executed": executed,
                "unique_executed": unique,
                "no_duplicate": executed == unique,
                "complete": self.done,
                "all_once": self.done and executed == unique == self.total_tasks,
            },
            "final_diff": self.final_diff,
            "whatif": whatif,
        }


# ----------------------------------------------------------------------------
# 副本预算收益对比（同一份特征、同一组卡上限，跑 4/5/6 份三种配置）
# ----------------------------------------------------------------------------
def evaluate_copy_budgets(
    features: Any, pair_caps: list[int], budgets: tuple[int, ...] = COPY_BUDGETS
) -> list[dict[str, Any]]:
    """对每个总份数预算完整跑一遍真实调度（无暂停），返回工程师视角的收益指标。"""
    results: list[dict[str, Any]] = []
    for c_total in budgets:
        eng = MoEEngine(features, pair_caps, c_total).run_all()
        unused = [
            sum(r["cards"][c]["cap"] - r["cards"][c]["processed"] for r in eng.rounds)
            for c in range(N_CARDS)
        ]
        offered = [eng.round_no * eng.caps[c] for c in range(N_CARDS)]
        results.append({
            "total_copies": c_total,
            "rounds": eng.round_no,
            "placement": eng.copies,
            "card_experts": {str(c): eng.card_experts[c] for c in range(N_CARDS)},
            "card_totals": eng.card_totals,
            "unused_slots": unused,
            "offered_slots": offered,
            "card_utilization": [
                round(eng.card_totals[c] / offered[c], 4) if offered[c] else 0.0
                for c in range(N_CARDS)
            ],
            "final_diff": eng.final_diff,
        })
    base_rounds = results[0]["rounds"]
    for r in results:
        r["speedup_vs_c4"] = round(base_rounds / r["rounds"], 3) if r["rounds"] else 1.0
        r["round_reduction_pct"] = round(
            100.0 * (base_rounds - r["rounds"]) / base_rounds, 1
        ) if base_rounds else 0.0
    return results
