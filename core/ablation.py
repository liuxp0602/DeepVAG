"""DeepVAG、表3消融与补充敏感性实验的共享实现。"""

# =========================================================================
# Module 1: Runtime Configuration and Common Utilities
# 模块1：运行环境、数据集配置和通用辅助函数
# =========================================================================

# 标准库依赖
from collections import Counter, deque
from dataclasses import dataclass
import datetime
import heapq
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

# 当前代码目录；数据和结果的相对路径均以此为基准，不受PyCharm工作目录影响。
SCRIPT_DIR = Path(__file__).resolve().parent

# 将Matplotlib缓存固定在代码目录。
MPL_CONFIG_DIR = SCRIPT_DIR / ".matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
Path(os.environ["MPLCONFIGDIR"]).mkdir(
    parents=True,
    exist_ok=True,
)

# 第三方依赖
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def configure_plot_style() -> None:
  """输入：无；输出：无。统一设置论文图片的字体、字号和坐标轴样式。"""
  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.sans-serif": [
          "SimSun",
          "SimHei",
          "Microsoft YaHei",
          "DejaVu Sans",
      ],
      "font.serif": [
          "Times New Roman",
          "DejaVu Serif",
      ],
      "mathtext.fontset": "stix",
      "font.size": 8,
      "axes.titlesize": 9,
      "axes.labelsize": 8,
      "xtick.labelsize": 7,
      "ytick.labelsize": 7,
      "legend.fontsize": 6.5,
      "axes.spines.right": False,
      "axes.spines.top": False,
      "axes.unicode_minus": False,
      "pdf.fonttype": 42,
      "ps.fonttype": 42,
  })


configure_plot_style()

# PM4Py在XES日志读取和最终Petri网结构指标（generalization/simplicity/soundness）中使用。
try:
  import pm4py
  from pm4py.objects.conversion.dfg import (
      converter as dfg_converter,
  )
except ImportError:
  pm4py = None
  dfg_converter = None
  print(
      "WARNING: PM4Py is not installed. "
      "Built-in REACH alignment evaluation remains available."
  )
  print("Install PM4Py when needed: pip install pm4py")

# Trace表示一条活动编号轨迹；EventLog表示多条轨迹。
Trace = List[int]
EventLog = List[Trace]

# 数据文件与代码放在同一目录；键为数据集名称，值为实际文件名。
DATASET_LOGS: Dict[str, str] = {
    "Sepsis Cases": "Sepsis Cases-Event Log2.txt",
    "BPI Challenge 2012": "BPIC_Challenge_2012.extract.complete.txt",
    "BPI Challenge 2013": "BPI_Challenge_2013_incidents.extract.txt",
    "BPI Challenge 2019": "BPI_Challenge_2019.txt",
    "DomesticDeclarations": "DomesticDeclarations.txt",
    "Road_Traffic": "Road_Traffic_Fine_Management_Process.txt",
}

# ----------------------------- 用户运行配置区 -----------------------------
# 修改以下参数后直接点击PyCharm的Run，无需填写命令行参数。

# False运行SELECTED_DATASET；True依次运行DATASET_LOGS中本地存在的数据集。
RUN_ALL_DATASETS = True

# 单数据集名称，必须与DATASET_LOGS中的键一致。
SELECTED_DATASET = "Sepsis Cases"

# DeepVAG训练轮数（因引入保守先验初始图热启动与争议边聚焦博弈，60轮即可充分收敛）。
EPOCHS = 60

# DeepVAG出价目标的归一化模式：
# "common"：适应度与精确度共用一个Hill半饱和尺度，保持两类估值的跨代理可比性。
# "separate"：两方分别使用各自的Hill半饱和尺度，增强各自内部的动态范围。
BID_NORMALIZATION_MODE = "separate"

# 博弈均衡指数 GEI(M|L) = (F + P)/2 - (beta / 2) * (F - P)^2 的极化惩罚系数 beta in (0, 1]。
GEI_BETA = 0.5

# 开启GEI状态自适应平衡调制（第2版高分核心设置，自动抑制适应度与精确度单边极化）。
USE_GEI_MODULATED_VALUATION = True

# 结果保存目录。
OUTPUT_DIR = SCRIPT_DIR / f"results_{BID_NORMALIZATION_MODE}"

# None自动选择设备；"cpu"强制CPU；"cuda"强制GPU。
DEVICE: Optional[str] = "cpu"

# 实验随机种子。
RANDOM_SEED = 42

# 候选边空间：observed为实际直接跟随边，expanded增加两跳边，all为全部边。
CANDIDATE_MODE = "observed"

# 精确度状态的上下文长度：恢复为2（与论文第5.1节二阶上下文状态精确度严格一致，避免长循环轨迹下的状态稀疏崩溃）。
PRECISION_CONTEXT_ORDER = 2

# 连续边概率转换为0-1邻接矩阵的阈值。
GRAPH_THRESHOLD = 0.5

# True保留A→A自循环；False强制删除邻接矩阵对角线。
ALLOW_SELF_LOOPS = True

# 重复运行次数。
EXPERIMENT_REPEATS = 5
ABLATION_METHODS = ("Full", "NoPrior", "NoGAT", "EdgeParam", "NoGame", "FirstPrice")

# ------------------------- 先验图与REACH对齐训练配置 -------------------------
# 启用基于保守启发式挖掘（Heuristics Miner依赖度+主干连通性）的先验初始图热启动：
# 共识边默认保留（0.85），明显噪声边默认过滤（0.05），争议边位于阈值（0.50）附近交由Vickrey拍卖博弈决定增删。
USE_PRIOR_WARM_START = True
PRIOR_CONSENSUS_PROB = 0.85
PRIOR_CONFLICT_PROB = 0.50
PRIOR_NOISE_PROB = 0.05

# 每轮训练抽样多少条争议边通过REACH最优对齐计算真实边际价值 v_F 和 v_P。
SAMPLE_CONFLICT_EDGES_PER_EPOCH = 16

# 每轮额外抽样多少条共识边作为价值锚点。
SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH = 4

# 每轮额外抽样少量低频但真实出现过的噪声候选边，避免噪声先验成为不可逆硬删除。
SAMPLE_NOISE_EDGES_PER_EPOCH = 0

# 所有方法统一使用的共识边先验融合强度；噪声边不再进行硬锁定式融合。
PRIOR_CONSENSUS_BLEND = 0.35

# 每种方法完成网络初始化并载入共同初始图后，重置训练随机流，改善配对比较公平性。
TRAINING_SEED_OFFSET = 100000

# 训练阶段REACH对齐使用的轨迹变体累计频次覆盖率上限（1.0表示使用100%全部唯一变体）。
TRAINING_VARIANT_COVERAGE = 1.0

# 最终评价阶段是否优先使用内置REACH最优对齐引擎。
USE_REACH_FOR_FINAL_ALIGNMENT = True


def resolve_log_path(
    log_path: Union[str, os.PathLike],
) -> Path:
  """输入：日志文件名或路径；输出：验证存在后的绝对Path。"""
  path = Path(log_path).expanduser()

  if not path.is_absolute():
    path = SCRIPT_DIR / path

  path = path.resolve()

  if not path.is_file():
    raise FileNotFoundError(
        f"找不到真实数据集文件: {path}\n"
        f"请把数据文件与代码放在同一目录: {SCRIPT_DIR}"
    )

  return path


def validate_user_config() -> None:
  """输入：顶部全局配置；输出：无。配置非法时抛出ValueError。"""
  if SELECTED_DATASET not in DATASET_LOGS:
    available = ", ".join(DATASET_LOGS)
    raise ValueError(
        f"未知数据集: {SELECTED_DATASET!r}。" f"可选名称为: {available}"
    )

  if EPOCHS < 1:
    raise ValueError(f"EPOCHS必须大于等于1，当前值为{EPOCHS}")

  if DEVICE not in {None, "cpu", "cuda"}:
    raise ValueError(
        f"DEVICE只能是None、'cpu'或'cuda'，当前值为{DEVICE!r}"
    )

  if CANDIDATE_MODE not in {
      "observed",
      "expanded",
      "all",
  }:
    raise ValueError(
        "CANDIDATE_MODE只能是observed、expanded或all，"
        f"当前值为{CANDIDATE_MODE!r}"
    )

  if PRECISION_CONTEXT_ORDER < 1:
    raise ValueError(
        "PRECISION_CONTEXT_ORDER必须大于等于1，"
        f"当前值为{PRECISION_CONTEXT_ORDER}"
    )

  if not 0.0 <= GRAPH_THRESHOLD <= 1.0:
    raise ValueError(
        f"GRAPH_THRESHOLD必须位于[0,1]，当前值为{GRAPH_THRESHOLD}"
    )

  if not isinstance(ALLOW_SELF_LOOPS, bool):
    raise ValueError(
        f"ALLOW_SELF_LOOPS必须是bool，当前值为{ALLOW_SELF_LOOPS!r}"
    )

  if BID_NORMALIZATION_MODE not in {"separate", "common"}:
    raise ValueError(
        "BID_NORMALIZATION_MODE只能是'separate'或'common'，"
        f"当前值为{BID_NORMALIZATION_MODE!r}"
    )

  if not 0.0 < float(GEI_BETA) <= 1.0:
    raise ValueError(f"GEI_BETA必须位于(0, 1]，当前值为{GEI_BETA}")


_DET_RNG = np.random.RandomState(42)


def set_seed(seed: int = 42) -> None:
  """输入：整数seed；输出：无。固定各随机数生成器的随机种子。"""
  global _DET_RNG
  random.seed(seed)
  np.random.seed(seed)
  _DET_RNG = np.random.RandomState(seed)
  torch.manual_seed(seed)

  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def f1_score(
    fitness: float,
    precision: float,
) -> float:
  """输入：fitness和precision；输出：二者的调和平均F1。"""
  denominator = fitness + precision

  if denominator == 0:
    return 0.0

  return 2.0 * fitness * precision / denominator


def gei_score(
    fitness: float,
    precision: float,
    beta: float = GEI_BETA,
) -> float:
  """
  输入：fitness、precision 和极化惩罚系数 beta in (0, 1]；
  输出：论文定理3定义的博弈均衡指数（Game-Theoretic Equilibrium Index, GEI）：
      GEI(M|L) = (F + P) / 2 - (beta / 2) * (F - P)^2
  """
  if fitness <= 0.0 and precision <= 0.0:
    return 0.0
  mean_term = 0.5 * (float(fitness) + float(precision))
  penalty_term = 0.5 * float(beta) * ((float(fitness) - float(precision)) ** 2)
  return float(np.clip(mean_term - penalty_term, 0.0, 1.0))


def _as_hard_graph(
    adj_matrix: Union[np.ndarray, torch.Tensor],
    threshold: Optional[float] = None,
    allow_self_loops: Optional[bool] = None,
) -> np.ndarray:
  """输入：连续邻接矩阵、阈值和自循环开关；输出：0-1邻接矩阵。"""
  if isinstance(adj_matrix, torch.Tensor):
    adj_matrix = adj_matrix.detach().cpu().numpy()

  matrix = np.asarray(adj_matrix)

  if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
    raise ValueError(f"adj_matrix必须是方阵，当前形状为{matrix.shape}")

  threshold = GRAPH_THRESHOLD if threshold is None else float(threshold)

  if not 0.0 <= threshold <= 1.0:
    raise ValueError(f"threshold必须位于[0,1]，当前值为{threshold}")

  graph = (matrix >= threshold).astype(np.float32)

  keep_self_loops = (
      ALLOW_SELF_LOOPS if allow_self_loops is None else allow_self_loops
  )

  if not keep_self_loops:
    np.fill_diagonal(graph, 0.0)

  return graph


# =========================================================================
# Module 1.5: REACH Alignment Engine (Exact Port of REACH Paper & Java Source)
# 模块1.5：REACH最优对齐加速引擎（严格对照REACH论文Algorithm 1-9及Java源码）
# =========================================================================

REACH_COST_SYNC: int = 1
REACH_COST_SILENT: int = 1
REACH_COST_ASYNC: int = 10_000_000_000

MOVE_SYNC: int = 1
MOVE_LOG: int = 2       # 对应论文 (sigma[i], >>)，源码 JUMP_IN_MODEL
MOVE_MODEL: int = 3     # 对应论文 (>>, t)，源码 JUMP_IN_TRACE
MOVE_SILENT: int = 4    # 对应静默变迁移动 (>>, tau)


# def _blend_prior_probabilities(
#     probability: torch.Tensor,
#     prior_adj: torch.Tensor,
#     consensus_mask: torch.Tensor,
# ) -> torch.Tensor:
#   """所有学习方法共用的共识边与噪声边软先验融合；争议边完全由博弈网络决定。"""
#   if not USE_PRIOR_WARM_START:
#     return probability
#   alpha = float(PRIOR_CONSENSUS_BLEND)
#   noise_mask = (prior_adj <= (PRIOR_NOISE_PROB + 1e-4)).to(probability.dtype) * (1.0 - consensus_mask)
#   blend_weight = alpha * consensus_mask + 0.55 * noise_mask
#   return (
#       blend_weight * prior_adj
#       + (1.0 - blend_weight) * probability
#   )
def _blend_prior_probabilities(
    probability: torch.Tensor,
    prior_adj: torch.Tensor,
    consensus_mask: torch.Tensor,
    ablation_mode: str = "Full",
) -> torch.Tensor:
  """所有学习方法共用的共识边与噪声边软先验融合；争议边完全由博弈网络决定。"""
  if not USE_PRIOR_WARM_START:
    return probability
  if ablation_mode == "NoPrior":
    # NoPrior下不使用噪声先验抑制，仅保留微弱连通性下界防止大图起止路径断连
    blend_weight = 0.20 * consensus_mask
    return blend_weight * prior_adj + (1.0 - blend_weight) * probability
  alpha = float(PRIOR_CONSENSUS_BLEND)
  noise_mask = (prior_adj <= (PRIOR_NOISE_PROB + 1e-4)).to(probability.dtype) * (1.0 - consensus_mask)
  blend_weight = alpha * consensus_mask + 0.55 * noise_mask
  return (
      blend_weight * prior_adj
      + (1.0 - blend_weight) * probability
  )


@dataclass
class WorkflowPetriNet:
  """
  用于REACH对齐的Workflow Petri网表示（Definition 3 & Definition 5）。
  每个库所p用整数编号 0..num_places-1，每个变迁t用整数编号 0..num_transitions-1。
  """
  num_places: int
  num_transitions: int
  initial_marking: Tuple[int, ...]
  final_marking: Tuple[int, ...]
  final_places: Set[int]
  trans_inputs: List[Tuple[int, ...]]
  trans_outputs: List[Tuple[int, ...]]
  trans_labels: List[int]
  place_out_transitions: List[Tuple[int, ...]]
  activity_to_transitions: Dict[int, Tuple[int, ...]]


def build_workflow_net_from_dfg(
    graph: np.ndarray,
    num_activities: int,
    start_activities: Set[int],
    end_activities: Set[int],
    singleton_activities: Optional[Set[int]] = None,
) -> WorkflowPetriNet:
  """
  将0-1直接跟随图（DFG）转化为具有单一源库所p_i和单一汇库所p_o的Workflow Net（与PM4Py dfg_converter同构）：
  - 库所 p_0 .. p_{N-1} 对应每个活动执行后的状态，p_N 为初始库所 p_i，p_{N+1} 为终止库所 p_o。
  - 同时兼容单活动轨迹节点 singleton_activities，并确保训练中间态候选图具备从 p_i 到 p_o 的连通路径。
  """
  n = int(num_activities)
  p_start = n
  p_end = n + 1
  num_places = n + 2

  active_nodes = set(
      int(idx)
      for idx in (
          np.where((graph.sum(axis=0) + graph.sum(axis=1)) > 0)[0].tolist()
      )
  ) | set(singleton_activities or ())

  eff_starts = (set(start_activities) & active_nodes) or set(start_activities)
  eff_ends = (set(end_activities) & active_nodes) or set(end_activities)
  if not eff_starts and n > 0:
    eff_starts = {0}
  if not eff_ends and n > 0:
    eff_ends = {n - 1}

  trans_inputs: List[Tuple[int, ...]] = []
  trans_outputs: List[Tuple[int, ...]] = []
  trans_labels: List[int] = []
  place_out_lists: List[List[int]] = [[] for _ in range(num_places)]
  act_to_trans: Dict[int, List[int]] = {a: [] for a in range(n)}

  def add_transition(in_place: int, out_place: int, label: int) -> None:
    t_id = len(trans_labels)
    trans_inputs.append((in_place,))
    trans_outputs.append((out_place,))
    trans_labels.append(label)
    place_out_lists[in_place].append(t_id)
    if label >= 0:
      act_to_trans[label].append(t_id)

  for a in sorted(eff_starts):
    add_transition(p_start, a, a)

  rows, cols = np.nonzero(graph > 0)
  for u, v in zip(rows.tolist(), cols.tolist()):
    add_transition(int(u), int(v), int(v))

  for a in sorted(eff_ends):
    add_transition(a, p_end, -1)

  return WorkflowPetriNet(
      num_places=num_places,
      num_transitions=len(trans_labels),
      initial_marking=(p_start,),
      final_marking=(p_end,),
      final_places={p_end},
      trans_inputs=trans_inputs,
      trans_outputs=trans_outputs,
      trans_labels=trans_labels,
      place_out_transitions=[tuple(lst) for lst in place_out_lists],
      activity_to_transitions={k: tuple(v) for k, v in act_to_trans.items()},
  )


class REACHAligner:
  """
  严格按照 REACH 论文（Casas-Ramos et al., ESWA 2024）Algorithm 1–9
  以及作者 Java 源码实现的 A* 最优对齐与对齐精确度计算器。
  """

  def __init__(
      self,
      wnet: WorkflowPetriNet,
      num_activities: int,
      use_srmodel: bool = True,
      use_srlog: bool = True,
      use_greedy_bound: bool = True,
  ) -> None:
    self.wnet = wnet
    self.num_activities = num_activities
    self.use_srmodel = use_srmodel
    self.use_srlog = use_srlog
    self.use_greedy_bound = use_greedy_bound

    self.p_enabled: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    self.p_exec: Dict[Tuple[Tuple[int, ...], int], Tuple[int, ...]] = {}
    self.enabled_activities_cache: Dict[Tuple[int, ...], Set[int]] = {}
    self.required_activities_cache: Dict[Tuple[int, ...], Set[int]] = {}

    self.alive_activities: Dict[Tuple[int, ...], Set[int]] = {}
    self.min_model_cost_to_end: Dict[Tuple[int, ...], int] = {}
    self.next_trans_to_end: Dict[Tuple[int, ...], int] = {}

    self._less_states_model_init()

    self.least_cost_raw: int = self._compute_shortest_path_cost()
    self.least_cost_async: int = self.least_cost_raw // REACH_COST_ASYNC

  def enabled_transitions(
      self,
      marking: Tuple[int, ...],
  ) -> Tuple[int, ...]:
    """对应 Algorithm 4: EnabledTransitions(M, p)。"""
    cached = self.p_enabled.get(marking)
    if cached is not None:
      return cached

    marking_set = set(marking)
    candidates: List[int] = []
    seen: Set[int] = set()
    for place in marking:
      for t_id in self.wnet.place_out_transitions[place]:
        if t_id not in seen:
          seen.add(t_id)
          in_places = self.wnet.trans_inputs[t_id]
          if len(in_places) == 1 or all(p in marking_set for p in in_places):
            candidates.append(t_id)

    result = tuple(candidates)
    self.p_enabled[marking] = result
    return result

  def execute_transition(
      self,
      marking: Tuple[int, ...],
      transition: int,
  ) -> Tuple[int, ...]:
    """对应 Algorithm 5: ExecuteTransition(M, t, p)。"""
    key = (marking, transition)
    cached = self.p_exec.get(key)
    if cached is not None:
      return cached

    if len(marking) == 1 and len(self.wnet.trans_inputs[transition]) == 1:
      new_marking = self.wnet.trans_outputs[transition]
    else:
      tokens = list(marking)
      for p in self.wnet.trans_inputs[transition]:
        tokens.remove(p)
      tokens.extend(self.wnet.trans_outputs[transition])
      new_marking = tuple(sorted(tokens))

    self.p_exec[key] = new_marking
    return new_marking

  def is_final(self, marking: Tuple[int, ...]) -> bool:
    """检查当前标识是否为终止标识 M_f。"""
    return marking == self.wnet.final_marking

  def required_transitions_activities(
      self,
      marking: Tuple[int, ...],
  ) -> Set[int]:
    """对应 Algorithm 3 Line 8: RequiredTransitions(M) 返回必经非静默活动集合。"""
    cached = self.required_activities_cache.get(marking)
    if cached is not None:
      return cached

    required_acts: Set[int] = set()
    places_queue = deque(marking)
    places_visited: Set[int] = set()

    while places_queue:
      place = places_queue.popleft()
      if place in places_visited:
        continue
      places_visited.add(place)

      if place in self.wnet.final_places:
        continue

      transitions = self.wnet.place_out_transitions[place]
      if len(transitions) != 1:
        continue

      tr = transitions[0]
      lbl = self.wnet.trans_labels[tr]
      if lbl >= 0:
        required_acts.add(lbl)

      for out_p in self.wnet.trans_outputs[tr]:
        if out_p not in places_visited:
          places_queue.append(out_p)

    self.required_activities_cache[marking] = required_acts
    return required_acts

  def heuristic(
      self,
      marking: Tuple[int, ...],
      trace_len: int,
      trace_idx: int,
      remaining_unique: Set[int],
  ) -> int:
    """对应 Algorithm 3 Line 1-7 与 ModelMoveRequired.java 第39-65行。"""
    required = self.required_transitions_activities(marking)
    trace_left = trace_len - trace_idx
    if not required:
      if trace_left == 0 and not self.is_final(marking):
        return self.min_model_cost_to_end.get(marking, REACH_COST_SILENT)
      return trace_left * REACH_COST_SYNC

    matched_count = len(required & remaining_unique)
    missing_count = len(required) - matched_count
    h = (
        missing_count * REACH_COST_ASYNC
        + max(0, trace_left - matched_count) * REACH_COST_SYNC
    )
    if h == 0 and not self.is_final(marking):
      h = REACH_COST_SILENT
    return h

  def _less_states_model_init(self) -> None:
    """对应 Algorithm 8: 两阶段探索可达状态图，预计算每个可达状态M的alive活动集合与到终点的最短模型路径。"""
    init_m = self.wnet.initial_marking
    final_m = self.wnet.final_marking
    explored_alive: Dict[Tuple[int, ...], Set[int]] = {init_m: set()}
    explored_pred: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {
        init_m: set()
    }
    pred_edges: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], int]]] = {
        init_m: []
    }
    states_stack: List[Tuple[int, ...]] = [init_m]
    visited_phase1: Set[Tuple[int, ...]] = set()
    final_states: List[Tuple[int, ...]] = []

    while states_stack:
      m = states_stack.pop()
      is_new_state = m not in visited_phase1
      visited_phase1.add(m)

      curr_alive = explored_alive.setdefault(m, set())
      etrs = self.enabled_transitions(m)
      for etr in etrs:
        m_c = self.execute_transition(m, etr)
        lbl = self.wnet.trans_labels[etr]
        if lbl >= 0:
          curr_alive.add(lbl)

        already_known = m_c in explored_alive
        explored_alive.setdefault(m_c, set())
        explored_pred.setdefault(m_c, set()).add(m)
        pred_edges.setdefault(m_c, []).append((m, etr))
        if not already_known:
          states_stack.append(m_c)

      if is_new_state and self.is_final(m):
        final_states.append(m)

    # 反向 Dijkstra 计算每个可达状态到 final_marking 的精确最短模型路径代价
    dist_to_end: Dict[Tuple[int, ...], int] = {}
    next_tr_map: Dict[Tuple[int, ...], int] = {}
    if final_m in visited_phase1:
      dist_to_end[final_m] = 0
      pq: List[Tuple[int, Tuple[int, ...]]] = [(0, final_m)]
      while pq:
        d, curr_m = heapq.heappop(pq)
        if d > dist_to_end.get(curr_m, 10**18):
          continue
        for parent_m, tr in pred_edges.get(curr_m, ()):
          lbl = self.wnet.trans_labels[tr]
          step_cost = REACH_COST_SILENT if lbl < 0 else REACH_COST_ASYNC
          new_d = d + step_cost
          if new_d < dist_to_end.get(parent_m, 10**18):
            dist_to_end[parent_m] = new_d
            next_tr_map[parent_m] = tr
            heapq.heappush(pq, (new_d, parent_m))

    self.min_model_cost_to_end = dist_to_end
    self.next_trans_to_end = next_tr_map

    if self.use_srlog:
      phase2_stack: List[Tuple[int, ...]] = list(
          final_states if final_states else visited_phase1
      )
      visited_phase2: Set[Tuple[int, ...]] = set()

      while phase2_stack:
        m = phase2_stack.pop()
        first_visit = m not in visited_phase2
        visited_phase2.add(m)
        m_alive = explored_alive.get(m, set())

        for pred_m in explored_pred.get(m, ()):
          pred_alive = explored_alive[pred_m]
          prev_size = len(pred_alive)
          pred_alive |= m_alive
          if first_visit or len(pred_alive) != prev_size:
            phase2_stack.append(pred_m)

      self.alive_activities = explored_alive

  def _complete_alignment_from_state(
      self,
      marking: Tuple[int, ...],
      trace: Tuple[int, ...],
      trace_idx: int,
      prefix_cost: int,
      prefix_moves: List[Tuple[int, int, int]],
  ) -> Tuple[int, List[Tuple[int, int, int]]]:
    """当遇到状态上限时，沿预计算的最短模型路径精确补全完整对齐序列。"""
    moves = list(prefix_moves)
    total_cost = prefix_cost

    for pos in range(trace_idx, len(trace)):
      act = trace[pos]
      moves.append((MOVE_LOG, act, -1))
      total_cost += REACH_COST_ASYNC

    curr_m = marking
    safety = 0
    while not self.is_final(curr_m):
      tr = self.next_trans_to_end.get(curr_m)
      if tr is None or safety > self.wnet.num_transitions + 5:
        total_cost += REACH_COST_ASYNC
        break
      lbl = self.wnet.trans_labels[tr]
      if lbl < 0:
        moves.append((MOVE_SILENT, -1, -1))
        total_cost += REACH_COST_SILENT
      else:
        moves.append((MOVE_MODEL, -1, lbl))
        total_cost += REACH_COST_ASYNC
      curr_m = self.execute_transition(curr_m, tr)
      safety += 1

    return total_cost, moves

  def less_states_log_srmodel(
      self,
      marking: Tuple[int, ...],
      remaining_unique: Set[int],
  ) -> bool:
    """对应 Algorithm 6: LessStatesLog (SRModel)。"""
    if not self.use_srmodel or self.is_final(marking):
      return False

    etrs = self.enabled_transitions(marking)
    if not etrs:
      return False

    for tr in etrs:
      lbl = self.wnet.trans_labels[tr]
      if lbl < 0:
        return False
      if lbl in remaining_unique:
        return False

    return True

  def less_states_model_srlog(
      self,
      marking: Tuple[int, ...],
      trace_idx: int,
      trace_len: int,
      next_activity: int,
      srmodel_applied: bool,
  ) -> bool:
    """对应 Algorithm 7: LessStatesModel (SRLog)。"""
    if not self.use_srlog or srmodel_applied or trace_idx >= trace_len:
      return False

    alive = self.alive_activities.get(marking)
    if alive is None:
      return False

    return next_activity not in alive

  def _generate_neighbors(
      self,
      trace: Tuple[int, ...],
      suffix_sets: List[Set[int]],
      marking: Tuple[int, ...],
      trace_idx: int,
      cost: int,
      max_cost: int,
      apply_state_reduction: bool = True,
  ) -> List[Tuple[int, int, Tuple[int, ...], int, Tuple[int, int, int]]]:
    """对应 Algorithm 2: AddNeighbors。"""
    trace_len = len(trace)
    etrs = self.enabled_transitions(marking)
    etrs_set = set(etrs)
    neighbors: List[
        Tuple[int, int, Tuple[int, ...], int, Tuple[int, int, int]]
    ] = []

    srmodel_skip_log = False
    if trace_idx < trace_len:
      activity = trace[trace_idx]
      trs = self.wnet.activity_to_transitions.get(activity, ())

      for tr in trs:
        if tr in etrs_set:
          new_m = self.execute_transition(marking, tr)
          new_i = trace_idx + 1
          new_c = cost + REACH_COST_SYNC
          new_h = self.heuristic(
              new_m, trace_len, new_i, suffix_sets[new_i]
          )
          if new_c + new_h <= max_cost:
            neighbors.append(
                (new_c + new_h, new_c, new_m, new_i, (MOVE_SYNC, activity, activity))
            )

      if apply_state_reduction:
        srmodel_skip_log = self.less_states_log_srmodel(
            marking, suffix_sets[trace_idx]
        )
      if not srmodel_skip_log:
        new_m = marking
        new_i = trace_idx + 1
        new_c = cost + REACH_COST_ASYNC
        new_h = self.heuristic(
            new_m, trace_len, new_i, suffix_sets[new_i]
        )
        if new_c + new_h <= max_cost:
          neighbors.append(
              (new_c + new_h, new_c, new_m, new_i, (MOVE_LOG, activity, -1))
          )

    srlog_skip_model = False
    if apply_state_reduction and trace_idx < trace_len:
      srlog_skip_model = self.less_states_model_srlog(
          marking,
          trace_idx,
          trace_len,
          trace[trace_idx],
          srmodel_skip_log,
      )

    if not srlog_skip_model:
      rem_set = suffix_sets[trace_idx]
      for tr in etrs:
        new_m = self.execute_transition(marking, tr)
        new_i = trace_idx
        lbl = self.wnet.trans_labels[tr]
        if lbl < 0:
          new_c = cost + REACH_COST_SILENT
          mv_type = MOVE_SILENT
        else:
          new_c = cost + REACH_COST_ASYNC
          mv_type = MOVE_MODEL
        new_h = self.heuristic(new_m, trace_len, new_i, rem_set)
        if new_c + new_h <= max_cost:
          neighbors.append(
              (new_c + new_h, new_c, new_m, new_i, (mv_type, -1, lbl))
          )

    return neighbors

  def align_greedy(
      self,
      trace: Tuple[int, ...],
      suffix_sets: List[Set[int]],
  ) -> int:
    """对应 Algorithm 9: 无回溯Best-First贪心搜索获取最优对齐代价上界 maxCost。"""
    trace_len = len(trace)
    curr_m = self.wnet.initial_marking
    curr_i = 0
    curr_c = 0
    visited: Set[Tuple[Tuple[int, ...], int]] = set()
    max_inf = 10**18

    while True:
      visited.add((curr_m, curr_i))
      if self.is_final(curr_m) and curr_i == trace_len:
        return curr_c

      neighbors = self._generate_neighbors(
          trace,
          suffix_sets,
          curr_m,
          curr_i,
          curr_c,
          max_inf,
          apply_state_reduction=True,
      )
      if not neighbors:
        return max_inf

      neighbors.sort(key=lambda item: (item[0], item[1]))
      chosen = None
      for cand in neighbors:
        if (cand[2], cand[3]) not in visited:
          chosen = cand
          break

      if chosen is None:
        return max_inf

      _, curr_c, curr_m, curr_i, _ = chosen

  def _compute_shortest_path_cost(self) -> int:
    """对应 Algorithm 1 Lines 11-13: ShortestPath(PN)。"""
    if self.wnet.initial_marking in self.min_model_cost_to_end:
      return self.min_model_cost_to_end[self.wnet.initial_marking]
    empty_trace: Tuple[int, ...] = ()
    suffix_sets: List[Set[int]] = [set()]
    cost, _ = self.align_trace(empty_trace, suffix_sets, use_greedy=False)
    return cost

  def align_trace(
      self,
      trace: Tuple[int, ...],
      suffix_sets: List[Set[int]],
      use_greedy: Optional[bool] = None,
      max_states: Optional[int] = None,
  ) -> Tuple[int, List[Tuple[int, int, int]]]:
    """
    对应 Algorithm 1 Lines 14-28: Align(PN, sigma, opt=false)。
    返回精确A*搜索得到的 (optimal_raw_cost, alignment_moves)。默认不设置状态上限；
    若显式设置上限且触发，则抛出异常，不静默返回近似对齐。
    """
    trace_len = len(trace)
    init_m = self.wnet.initial_marking

    if trace_len > 0:
      fast_m = init_m
      fast_moves: List[Tuple[int, int, int]] = []
      possible = True
      for act in trace:
        trs = self.wnet.activity_to_transitions.get(act, ())
        etrs = self.enabled_transitions(fast_m)
        matched_tr = next((tr for tr in trs if tr in etrs), None)
        if matched_tr is None:
          possible = False
          break
        fast_m = self.execute_transition(fast_m, matched_tr)
        fast_moves.append((MOVE_SYNC, act, act))
      if possible:
        if self.is_final(fast_m):
          return len(fast_moves) * REACH_COST_SYNC, fast_moves
        for tr in self.enabled_transitions(fast_m):
          if self.wnet.trans_labels[tr] < 0:
            nxt_m = self.execute_transition(fast_m, tr)
            if self.is_final(nxt_m):
              fast_moves.append((MOVE_SILENT, -1, -1))
              return (
                  (len(fast_moves) - 1) * REACH_COST_SYNC + REACH_COST_SILENT,
                  fast_moves,
              )

    enable_greedy = (
        self.use_greedy_bound if use_greedy is None else use_greedy
    )
    max_cost = (
        self.align_greedy(trace, suffix_sets)
        if enable_greedy and trace_len > 0
        else 10**18
    )

    init_h = self.heuristic(init_m, trace_len, 0, suffix_sets[0])
    open_pq: List[
        Tuple[
            int,
            int,
            int,
            Tuple[int, ...],
            int,
            int,
            Optional[Tuple[int, int, int]],
        ]
    ] = [(init_h, 0, 0, init_m, 0, -1, None)]

    best_cost_map: Dict[Tuple[Tuple[int, ...], int], int] = {(init_m, 0): 0}

    parent_links: List[Tuple[int, Optional[Tuple[int, int, int]]]] = []
    tie_counter = 0
    explored_count = 0

    def reconstruct_moves(node_id: int) -> List[Tuple[int, int, int]]:
      seq: List[Tuple[int, int, int]] = []
      cursor = node_id
      while cursor >= 0:
        p_id, mv = parent_links[cursor]
        if mv is not None:
          seq.append(mv)
        cursor = p_id
      seq.reverse()
      return seq

    while open_pq:
      _, curr_c, _, curr_m, curr_i, parent_id, move_taken = heapq.heappop(
          open_pq
      )

      if curr_c > best_cost_map.get((curr_m, curr_i), 10**18):
        continue

      my_node_id = len(parent_links)
      parent_links.append((parent_id, move_taken))

      if self.is_final(curr_m) and curr_i == trace_len:
        return curr_c, reconstruct_moves(my_node_id)

      explored_count += 1
      if max_states is not None and explored_count >= max_states:
        raise RuntimeError(
            "REACH alignment state limit reached; refusing to return an "
            "approximate alignment as an optimal result."
        )

      neighbors = self._generate_neighbors(
          trace,
          suffix_sets,
          curr_m,
          curr_i,
          curr_c,
          max_cost,
          apply_state_reduction=True,
      )

      for nxt_f, nxt_c, nxt_m, nxt_i, nxt_mv in neighbors:
        state_key = (nxt_m, nxt_i)
        if nxt_c < best_cost_map.get(state_key, 10**18):
          best_cost_map[state_key] = nxt_c
          tie_counter += 1
          heapq.heappush(
              open_pq,
              (nxt_f, nxt_c, tie_counter, nxt_m, nxt_i, my_node_id, nxt_mv),
          )

    raise RuntimeError(
        "REACH alignment search exhausted without reaching the final marking. "
        "Check workflow-net reachability and state-reduction assumptions."
    )


# =========================================================================
# Module 2: Event Log Environment, Prior Warm-Start & REACH Metrics
# 模块2：事件日志读取、先验初始图划分、REACH对齐指标与跨图缓存增量评估
# =========================================================================

class ProcessMiningEnv:
  def __init__(
      self,
      event_log: EventLog,
      activity_to_id: Optional[Dict[str, int]] = None,
      id_to_activity: Optional[Dict[int, str]] = None,
      precision_context_order: int = 2,
      graph_threshold: Optional[float] = None,
  ) -> None:
    self.event_log = [list(trace) for trace in event_log if len(trace) >= 1]
    if not self.event_log:
      raise ValueError("event_log must contain at least one non-empty trace")

    self.activity_to_id = (
        activity_to_id or self._build_default_activity_map(self.event_log)
    )
    self.id_to_activity = id_to_activity or {
        idx: name for name, idx in self.activity_to_id.items()
    }
    self.num_event_types = len(self.activity_to_id)

    self.graph_threshold = (
        GRAPH_THRESHOLD if graph_threshold is None else float(graph_threshold)
    )
    if not 0.0 <= self.graph_threshold <= 1.0:
      raise ValueError(
          f"graph_threshold must be in [0, 1], but got {self.graph_threshold}"
      )

    # 跨图与跨轮次对齐缓存，大幅加速训练与消融实验
    self._graph_eval_cache: Dict[Tuple[bytes, int, int], Dict[str, Any]] = {}

    self._build_simplified_log_cache()

    self.real_edge_counter = self._count_real_edges()
    self.transition_count_matrix = self._build_transition_count_matrix()
    self.real_edges = set(self.real_edge_counter)
    self.real_edge_mask = self.transition_count_matrix > 0
    self.start_activity_ids: Set[int] = {
        trace[0] for trace in self.event_log if trace
    }
    self.end_activity_ids: Set[int] = {
        trace[-1] for trace in self.event_log if trace
    }
    self.singleton_activity_ids: Set[int] = {
        trace[0] for trace in self.event_log if len(trace) == 1
    }

    self.set_candidate_mode("observed")

    self.precision_context_order = max(1, int(precision_context_order))
    self._build_precision_state_cache(self.precision_context_order)

    self.total_transitions = float(self.transition_count_matrix.sum())
    self.node_features_np = self._build_node_features()

    self._build_prior_and_edge_partitions()

    self.pm4py_log = None

  def _build_simplified_log_cache(self) -> None:
    """合并相同轨迹变体并预计算每条唯一变体在各位置 i 的后缀活动集合 toSet(sigma[i:])。"""
    variant_counter = Counter(tuple(trace) for trace in self.event_log if trace)
    sorted_variants = sorted(
        variant_counter.items(),
        key=lambda item: (-item[1], len(item[0])),
    )

    self.unique_traces: List[Tuple[int, ...]] = [
        item[0] for item in sorted_variants
    ]
    self.unique_weights: np.ndarray = np.asarray(
        [item[1] for item in sorted_variants],
        dtype=np.float64,
    )
    self.total_trace_weight: float = float(self.unique_weights.sum())

    self.unique_suffix_sets: List[List[Set[int]]] = []
    self.activity_to_variant_indices: Dict[int, Set[int]] = {
        a: set() for a in range(self.num_event_types)
    }

    for var_idx, trace in enumerate(self.unique_traces):
      L = len(trace)
      suffixes: List[Set[int]] = [set() for _ in range(L + 1)]
      running_set: Set[int] = set()
      for pos in range(L - 1, -1, -1):
        running_set = running_set | {trace[pos]}
        suffixes[pos] = running_set
      self.unique_suffix_sets.append(suffixes)

      for act in suffixes[0]:
        self.activity_to_variant_indices[act].add(var_idx)

    if TRAINING_VARIANT_COVERAGE >= 0.9999 or len(self.unique_traces) <= 64:
      self.train_variant_count = min(len(self.unique_traces), 300)
    else:
      cum_weights = np.cumsum(self.unique_weights) / max(
          self.total_trace_weight, 1.0
      )
      cutoff = int(np.searchsorted(cum_weights, TRAINING_VARIANT_COVERAGE)) + 1
      self.train_variant_count = min(
          len(self.unique_traces), max(64, cutoff)
      )

  def _build_prior_and_edge_partitions(self) -> None:
    """
    基于启发式流程挖掘（Heuristics Miner 依赖度 + 双向相对频次门控 + 最小轨迹支持度）
    构建先验初始软图 prior_adj（共识边=0.85, 争议边=0.50, 噪声边=0.05）：
    - 对真实大规模日志过滤极低频孤立异常点（如仅出现1次的异常节点），防止其因1/1=100%局部占比误入共识主干；
    - 边静态特征第3通道采用双向最小相对频次 min_dir_ratio（替代 prior_adj），避免 NoGAT 直接通过先验分档走捷径。
    """
    n = self.num_event_types
    counts = self.transition_count_matrix.astype(np.float32)
    cand_mask = self.candidate_edge_mask.astype(bool)
    num_traces = float(len(self.event_log))

    dep_matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
      for j in range(n):
        if not cand_mask[i, j]:
          continue
        if i == j:
          dep_matrix[i, i] = counts[i, i] / (counts[i, i] + 1.0)
        else:
          dep_matrix[i, j] = (counts[i, j] - counts[j, i]) / (
              counts[i, j] + counts[j, i] + 1.0
          )

    out_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    in_sums = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
    out_ratio = counts / out_sums
    in_ratio = counts / in_sums
    rel_matrix = np.maximum(out_ratio, in_ratio) * cand_mask.astype(np.float32)
    min_dir_ratio = np.minimum(out_ratio, in_ratio) * cand_mask.astype(
        np.float32
    )

    if num_traces >= 200.0:
      min_cons_cnt = max(5.0, 0.01 * num_traces)
      high_support_cnt = max(10.0, 0.02 * num_traces)
      min_noise_cnt = 2.0
      min_ratio_gate = 0.02
    else:
      min_cons_cnt = 1.0
      high_support_cnt = float("inf")
      min_noise_cnt = 0.0
      min_ratio_gate = 0.0

    backbone_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
      row_counts = counts[i].copy()
      row_counts[i] = 0.0
      row_counts[~cand_mask[i]] = 0.0
      if row_counts.max() >= min_cons_cnt:
        j_best = int(np.argmax(row_counts))
        if min_dir_ratio[i, j_best] >= min_ratio_gate:
          backbone_mask[i, j_best] = True

      col_counts = counts[:, i].copy()
      col_counts[i] = 0.0
      col_counts[~cand_mask[:, i]] = 0.0
      if col_counts.max() >= min_cons_cnt:
        u_best = int(np.argmax(col_counts))
        if min_dir_ratio[u_best, i] >= min_ratio_gate:
          backbone_mask[u_best, i] = True

    consensus_mask = cand_mask & (
        backbone_mask
        | (
            (dep_matrix >= 0.70)
            & (min_dir_ratio >= min_ratio_gate)
            & (counts >= min_cons_cnt)
            & ((rel_matrix >= 0.30) | (counts >= high_support_cnt))
        )
    )

    off_diag = ~np.eye(n, dtype=bool)
    noise_mask = (
        cand_mask
        & (~consensus_mask)
        & (
            (counts < min_noise_cnt)
            | (rel_matrix < 0.005)
            | (off_diag & (dep_matrix <= -0.15))
        )
    )

    conflict_mask = cand_mask & (~consensus_mask) & (~noise_mask)

    if not np.any(conflict_mask):
      conflict_mask = cand_mask & (~backbone_mask)
      consensus_mask = cand_mask & backbone_mask
      noise_mask = np.zeros((n, n), dtype=bool)

    self.dependency_matrix = dep_matrix
    self.relative_freq_matrix = rel_matrix
    self.min_dir_ratio_matrix = min_dir_ratio
    self.consensus_edge_mask = consensus_mask.astype(np.float32)
    self.conflict_edge_mask = conflict_mask.astype(np.float32)
    self.noise_edge_mask = noise_mask.astype(np.float32)

    prior_adj = np.zeros((n, n), dtype=np.float32)
    prior_adj[consensus_mask] = PRIOR_CONSENSUS_PROB
    prior_adj[conflict_mask] = PRIOR_CONFLICT_PROB
    prior_adj[noise_mask] = PRIOR_NOISE_PROB
    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(prior_adj, 0.0)
    self.prior_adj_np = prior_adj

    self.edge_static_features_np = np.stack(
        [
            rel_matrix,
            np.clip((dep_matrix + 1.0) * 0.5, 0.0, 1.0)
            * cand_mask.astype(np.float32),
            min_dir_ratio,
        ],
        axis=-1,
    ).astype(np.float32)

  def prune_unreachable_dfg_edges(
      self,
      graph: np.ndarray,
  ) -> np.ndarray:
    """仅保留位于真实start-to-end有向路径上的边；若不存在路径则返回空图，不伪造连通边。"""
    g = (np.asarray(graph, dtype=np.float32) >= self.graph_threshold).astype(
        np.float32
    )
    g *= self.candidate_edge_mask
    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(g, 0.0)
    if np.count_nonzero(g) == 0:
      return g

    start_ids = set(self.start_activity_ids)
    end_ids = set(self.end_activity_ids)
    if not start_ids or not end_ids:
      return g

    changed = True
    while changed:
      changed = False
      fwd = set(start_ids)
      q = deque(start_ids)
      while q:
        u = q.popleft()
        for v in np.where(g[u] > 0)[0]:
          v_int = int(v)
          if v_int not in fwd:
            fwd.add(v_int)
            q.append(v_int)

      bwd = set(end_ids)
      q = deque(end_ids)
      while q:
        v = q.popleft()
        for u in np.where(g[:, v] > 0)[0]:
          u_int = int(u)
          if u_int not in bwd:
            bwd.add(u_int)
            q.append(u_int)

      valid_nodes = fwd & bwd
      for u, v in np.argwhere(g > 0):
        if int(u) not in valid_nodes or int(v) not in valid_nodes:
          g[int(u), int(v)] = 0.0
          changed = True

    if np.count_nonzero(g) == 0:
      return np.zeros_like(g, dtype=np.float32)
    return g

  def _build_pm4py_log(self):
    """输入内部整数事件日志；输出供PM4Py使用的DataFrame日志。"""
    if pm4py is None:
      raise ImportError("需要PM4Py，请先执行: pip install pm4py")

    rows = []
    base_time = datetime.datetime(2000, 1, 1)

    for case_id, trace in enumerate(self.event_log):
      for event_index, activity_id in enumerate(trace):
        rows.append({
            "case:concept:name": str(case_id),
            "concept:name": self.id_to_activity.get(
                activity_id,
                str(activity_id),
            ),
            "time:timestamp": (
                base_time + datetime.timedelta(minutes=event_index)
            ),
        })

    dataframe = pd.DataFrame(rows)

    return pm4py.format_dataframe(
        dataframe,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )

  def _get_pm4py_log(self):
    """输入无；输出延迟构造并缓存的PM4Py日志。"""
    if self.pm4py_log is None:
      self.pm4py_log = self._build_pm4py_log()
    return self.pm4py_log

  @staticmethod
  def _build_default_activity_map(
      event_log: EventLog,
  ) -> Dict[str, int]:
    activities = sorted({event for trace in event_log for event in trace})
    return {str(activity): index for index, activity in enumerate(activities)}

  @classmethod
  def from_path(
      cls,
      path: Union[str, os.PathLike],
      case_col: Optional[str] = None,
      activity_col: Optional[str] = None,
      timestamp_col: Optional[str] = None,
      lifecycle_col: Optional[str] = None,
      graph_threshold: Optional[float] = None,
  ) -> "ProcessMiningEnv":
    """输入日志路径和可选列名；输出完成编码的流程挖掘环境。"""
    path = Path(path)

    if not path.is_file():
      raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    is_tabular = suffix in {".csv", ".tsv"}

    if suffix == ".txt":
      with path.open(
          "r",
          encoding="utf-8",
          errors="ignore",
      ) as file:
        first_line = file.readline()
      is_tabular = "," in first_line or "\t" in first_line

    if suffix == ".xes":
      traces = cls._load_xes(path)
    elif is_tabular:
      traces = cls._load_tabular(
          path,
          case_col,
          activity_col,
          timestamp_col,
          lifecycle_col,
      )
    else:
      traces = cls._load_sequence(path)

    activity_names = sorted(
        {activity for trace in traces for activity in trace}
    )

    activity_to_id = {
        name: index for index, name in enumerate(activity_names)
    }
    id_to_activity = {
        index: name for name, index in activity_to_id.items()
    }

    event_log = [
        [activity_to_id[activity] for activity in trace]
        for trace in traces
        if len(trace) >= 1
    ]

    return cls(
        event_log=event_log,
        activity_to_id=activity_to_id,
        id_to_activity=id_to_activity,
        graph_threshold=graph_threshold,
    )

  @staticmethod
  def _load_xes(path: Path) -> List[List[str]]:
    """输入XES文件；输出按案例组织的活动名称轨迹。"""
    if pm4py is None:
      raise ImportError("读取XES日志需要PM4Py，请先执行: pip install pm4py")

    log = pm4py.read_xes(str(path))
    traces: List[List[str]] = []
    missing_activity_events = 0

    for trace in log:
      activity_names = []

      for event in trace:
        activity = event.get("concept:name")

        if activity is None or not str(activity).strip():
          missing_activity_events += 1
          continue

        activity_names.append(str(activity).strip())

      if activity_names:
        traces.append(activity_names)

    singleton_count = sum(len(trace) == 1 for trace in traces)

    print(
        f"日志读取统计: traces={len(traces)}, "
        f"singleton_traces={singleton_count}, "
        f"missing_activity_events={missing_activity_events}"
    )

    return traces

  @staticmethod
  def _guess_col(
      columns: Sequence[str],
      candidates: Sequence[str],
      exclude: Optional[Sequence[str]] = None,
  ) -> Optional[str]:
    """优先进行完整列名匹配，失败后再进行模糊匹配。"""
    excluded = set(exclude or [])

    available = [
        (str(column).lower().strip(), column)
        for column in columns
        if column not in excluded
    ]

    for token in candidates:
      normalized_token = token.lower().strip()

      for normalized_column, original_column in available:
        if normalized_column == normalized_token:
          return original_column

    for token in candidates:
      normalized_token = token.lower().strip()

      matches = [
          (len(normalized_column), original_column)
          for normalized_column, original_column in available
          if normalized_token in normalized_column
      ]

      if matches:
        return min(
            matches,
            key=lambda item: item[0],
        )[1]

    return None

  @classmethod
  def _load_tabular(
      cls,
      path: Path,
      case_col: Optional[str],
      activity_col: Optional[str],
      timestamp_col: Optional[str],
      lifecycle_col: Optional[str],
  ) -> List[List[str]]:
    """输入CSV、TSV或表格型TXT；输出按案例组织的活动名称轨迹。"""
    suffix = path.suffix.lower()

    if suffix == ".tsv":
      separator = "\t"
    elif suffix == ".csv":
      separator = ","
    else:
      separator = None

    bad_line_count = 0

    def skip_bad_line(_: List[str]) -> None:
      nonlocal bad_line_count
      bad_line_count += 1
      return None

    dataframe = pd.read_csv(
        path,
        sep=separator,
        engine="python",
        on_bad_lines=skip_bad_line,
    )

    parsed_rows = len(dataframe)
    dataframe["_source_order"] = np.arange(parsed_rows)

    case_col = case_col or cls._guess_col(
        dataframe.columns,
        [
            "case:concept:name",
            "case_id",
            "case id",
            "caseid",
            "case",
        ],
    )

    activity_col = activity_col or cls._guess_col(
        dataframe.columns,
        [
            "concept:name",
            "activity",
            "activity_name",
            "task",
            "event",
        ],
        exclude=([case_col] if case_col is not None else None),
    )

    timestamp_col = timestamp_col or cls._guess_col(
        dataframe.columns,
        [
            "time:timestamp",
            "timestamp",
            "event_time",
            "time",
        ],
        exclude=[
            column
            for column in [case_col, activity_col]
            if column is not None
        ],
    )

    lifecycle_col = lifecycle_col or cls._guess_col(
        dataframe.columns,
        [
            "lifecycle:transition",
            "lifecycle",
            "transition",
        ],
        exclude=[
            column
            for column in [
                case_col,
                activity_col,
                timestamp_col,
            ]
            if column is not None
        ],
    )

    if case_col is None or activity_col is None:
      raise ValueError(
          "无法自动识别案例列或活动列。"
          f"当前列名为: {list(dataframe.columns)}"
      )

    selected_columns = [
        column
        for column in [
            case_col,
            activity_col,
            timestamp_col,
            lifecycle_col,
        ]
        if column is not None
    ]

    missing_columns = [
        column
        for column in selected_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
      raise ValueError(f"以下列不存在: {missing_columns}")

    if case_col == activity_col:
      raise ValueError(
          f"案例列和活动列不能相同，当前均为: {case_col!r}"
      )

    missing_case_mask = dataframe[case_col].isna() | (
        dataframe[case_col].astype(str).str.strip().eq("")
    )

    missing_activity_mask = dataframe[activity_col].isna() | (
        dataframe[activity_col].astype(str).str.strip().eq("")
    )

    missing_case_count = int(missing_case_mask.sum())
    missing_activity_count = int(missing_activity_mask.sum())

    valid_mask = ~(missing_case_mask | missing_activity_mask)
    dataframe = dataframe.loc[valid_mask].copy()

    dataframe[case_col] = dataframe[case_col].astype(str).str.strip()
    dataframe[activity_col] = dataframe[activity_col].astype(str).str.strip()

    lifecycle_filtered_count = 0

    if lifecycle_col is not None:
      complete_mask = (
          dataframe[lifecycle_col]
          .astype(str)
          .str.upper()
          .str.strip()
          .isin({"COMPLETE", "COMPLETED"})
      )

      lifecycle_filtered_count = int((~complete_mask).sum())
      dataframe = dataframe.loc[complete_mask].copy()

    timestamp_failure_count = 0

    if timestamp_col is not None:
      raw_timestamp = dataframe[timestamp_col]

      parsed_timestamp = pd.to_datetime(
          raw_timestamp,
          errors="coerce",
      )

      nonempty_timestamp = raw_timestamp.notna() & (
          raw_timestamp.astype(str).str.strip().ne("")
      )

      timestamp_failure_count = int(
          (nonempty_timestamp & parsed_timestamp.isna()).sum()
      )

      dataframe[timestamp_col] = parsed_timestamp

      dataframe = dataframe.sort_values(
          [
              case_col,
              timestamp_col,
              "_source_order",
          ],
          kind="mergesort",
      )

    traces = [
        group[activity_col].tolist()
        for _, group in dataframe.groupby(
            case_col,
            sort=False,
        )
        if len(group) >= 1
    ]

    singleton_count = sum(len(trace) == 1 for trace in traces)

    print(
        f"日志读取统计: parsed_rows={parsed_rows}, "
        f"bad_lines_skipped={bad_line_count}, "
        f"missing_case_rows={missing_case_count}, "
        f"missing_activity_rows={missing_activity_count}, "
        f"lifecycle_filtered_rows={lifecycle_filtered_count}, "
        f"timestamp_parse_failures={timestamp_failure_count}, "
        f"valid_events={len(dataframe)}, "
        f"traces={len(traces)}, "
        f"singleton_traces={singleton_count}"
    )

    return traces

  @staticmethod
  def _load_sequence(path: Path) -> List[List[str]]:
    """输入空格分隔序列日志；输出每行对应的一条活动轨迹。"""
    traces: List[List[str]] = []
    total_lines = 0
    empty_lines = 0

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as file:
      for line in file:
        total_lines += 1

        tokens = [
            token
            for token in line.strip().split()
            if token and token != "[EOC]"
        ]

        if tokens:
          traces.append(tokens)
        else:
          empty_lines += 1

    if not traces:
      raise ValueError(f"日志中没有有效轨迹: {path}")

    singleton_count = sum(len(trace) == 1 for trace in traces)

    print(
        f"日志读取统计: total_lines={total_lines}, "
        f"empty_lines={empty_lines}, "
        f"traces={len(traces)}, "
        f"singleton_traces={singleton_count}"
    )

    return traces

  def _count_real_edges(self) -> Counter:
    """输入整数事件日志；输出包含自循环的直接跟随边频次。"""
    edge_counter: Counter = Counter()

    for trace in self.event_log:
      for source, target in zip(trace[:-1], trace[1:]):
        edge_counter[(source, target)] += 1

    return edge_counter

  def _build_transition_count_matrix(self) -> np.ndarray:
    """输入整数事件日志；输出包含自循环的直接跟随频次矩阵。"""
    counts = np.zeros(
        (
            self.num_event_types,
            self.num_event_types,
        ),
        dtype=np.float32,
    )

    for trace in self.event_log:
      for source, target in zip(trace[:-1], trace[1:]):
        counts[source, target] += 1.0

    return counts

  def _build_precision_state_cache(
      self,
      context_order: int = 2,
  ) -> None:
    """根据有限阶上下文缓存状态频次和实际后继集合。"""
    state_to_index: Dict[Tuple[int, ...], int] = {}

    state_current: List[int] = []
    state_visit_weights: List[float] = []
    state_observed_sets: List[set] = []

    for trace in self.event_log:
      for index in range(len(trace) - 1):
        start = max(0, index - context_order + 1)

        state = tuple(trace[start : index + 1])
        next_activity = trace[index + 1]

        state_index = state_to_index.get(state)

        if state_index is None:
          state_index = len(state_current)
          state_to_index[state] = state_index
          state_current.append(trace[index])
          state_visit_weights.append(0.0)
          state_observed_sets.append(set())

        state_visit_weights[state_index] += 1.0
        state_observed_sets[state_index].add(next_activity)

    number_of_states = len(state_current)

    observed_mask = np.zeros(
        (
            number_of_states,
            self.num_event_types,
        ),
        dtype=bool,
    )

    for state_index, observed_set in enumerate(state_observed_sets):
      for next_activity in observed_set:
        observed_mask[state_index, next_activity] = True

    self.precision_state_current = np.asarray(
        state_current,
        dtype=np.int64,
    )

    self.precision_state_visit_weights = np.asarray(
        state_visit_weights,
        dtype=np.float32,
    )

    self.precision_state_observed_mask = observed_mask

    weight_by_current = np.zeros(
        self.num_event_types,
        dtype=np.float32,
    )

    observed_weight_by_edge = np.zeros(
        (
            self.num_event_types,
            self.num_event_types,
        ),
        dtype=np.float32,
    )

    for state_index, current_activity in enumerate(
        self.precision_state_current
    ):
      state_weight = self.precision_state_visit_weights[state_index]

      weight_by_current[current_activity] += state_weight

      observed_weight_by_edge[current_activity] += (
          observed_mask[state_index].astype(np.float32) * state_weight
      )

    self.precision_state_weight_by_current = weight_by_current
    self.precision_observed_weight_by_edge = observed_weight_by_edge

  def set_candidate_mode(
      self,
      mode: str = "observed",
  ) -> None:
    """输入候选边模式；输出对应的候选边掩码，并同步更新先验划分。"""
    observed = self.real_edge_mask.astype(bool)

    if mode == "observed":
      candidate = observed.copy()

    elif mode == "expanded":
      two_hop = (
          observed.astype(np.int32) @ observed.astype(np.int32)
      ) > 0
      candidate = observed | two_hop

    elif mode == "all":
      candidate = np.ones_like(observed, dtype=bool)

    else:
      raise ValueError(f"不支持的候选边模式: {mode}")

    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(candidate, False)

    self.candidate_mode = mode
    self.candidate_edge_mask = candidate.astype(np.float32)
    if hasattr(self, "total_transitions"):
      self._build_prior_and_edge_partitions()

  def _build_node_features(self) -> np.ndarray:
    """输入事件日志；输出每个活动的五维归一化节点特征。"""
    number_of_activities = self.num_event_types

    in_counts = np.zeros(number_of_activities, dtype=np.float32)
    out_counts = np.zeros(number_of_activities, dtype=np.float32)
    activity_counts = np.zeros(number_of_activities, dtype=np.float32)
    start_counts = np.zeros(number_of_activities, dtype=np.float32)
    end_counts = np.zeros(number_of_activities, dtype=np.float32)

    for trace in self.event_log:
      start_counts[trace[0]] += 1
      end_counts[trace[-1]] += 1

      for activity in trace:
        activity_counts[activity] += 1

      for source, target in zip(trace[:-1], trace[1:]):
        out_counts[source] += 1
        in_counts[target] += 1

    features = np.stack(
        [
            in_counts,
            out_counts,
            activity_counts,
            start_counts,
            end_counts,
        ],
        axis=1,
    )

    denominator = np.maximum(
        features.max(axis=0, keepdims=True),
        1.0,
    )

    return features / denominator

  def node_features(
      self,
      device: Union[torch.device, str] = "cpu",
  ) -> torch.Tensor:
    """输入运行设备；输出PyTorch节点特征张量。"""
    return torch.tensor(
        self.node_features_np,
        dtype=torch.float32,
        device=device,
    )

  def edge_static_features(
      self,
      device: Union[torch.device, str] = "cpu",
  ) -> torch.Tensor:
    """输入运行设备；输出每条边的静态先验特征张量 (N, N, 3)。"""
    return torch.tensor(
        self.edge_static_features_np,
        dtype=torch.float32,
        device=device,
    )

  def prior_adj_tensor(
      self,
      device: Union[torch.device, str] = "cpu",
  ) -> torch.Tensor:
    """返回先验初始软邻接矩阵张量。"""
    return torch.tensor(
        self.prior_adj_np,
        dtype=torch.float32,
        device=device,
    )

  def _has_start_end_path(self, graph: np.ndarray) -> bool:
    """判断DFG中是否存在至少一条真实的start-to-end有向路径。"""
    starts = set(self.start_activity_ids)
    ends = set(self.end_activity_ids)
    if not starts or not ends:
      return False
    if starts & ends:
      return True

    visited = set(starts)
    queue = deque(starts)
    while queue:
      u = queue.popleft()
      for v in np.flatnonzero(graph[u] > 0):
        v = int(v)
        if v in ends:
          return True
        if v not in visited:
          visited.add(v)
          queue.append(v)
    return False

  # -----------------------------------------------------------------------
  # REACH Alignment Evaluation (Training & Testing Unified + Cached)
  # -----------------------------------------------------------------------
  def evaluate_reach_alignment(
      self,
      adj_matrix: Union[np.ndarray, torch.Tensor],
      max_variants: Optional[int] = None,
      return_details: bool = False,
      base_cache_entry: Optional[Dict[str, Any]] = None,
      changed_edge: Optional[Tuple[int, int, str]] = None,
  ) -> Union[
      Tuple[float, float],
      Tuple[float, float, Dict[str, Any]],
  ]:
    """
    使用内置的 REACH 最优对齐算法计算候选图的：
    1. 全局对齐适应度 F(M|L)（严格遵循论文公式(1) 与 REACH Definition 9/10）
    2. 基于最优对齐状态与 Escaping-Edges 的全局对齐精确度 P(M|L)（严格遵循论文公式(2) 与 PrecisionNode.java）
    同时集成跨图哈希缓存 _graph_eval_cache 与变体级增量对齐加速。
    """
    graph = _as_hard_graph(adj_matrix, threshold=self.graph_threshold)

    num_vars = (
        len(self.unique_traces)
        if max_variants is None
        else min(len(self.unique_traces), int(max_variants))
    )
    ctx_order = self.precision_context_order

    cache_key = (graph.tobytes(), num_vars, ctx_order)
    cached_entry = self._graph_eval_cache.get(cache_key)
    if cached_entry is not None:
      if return_details:
        return (
            cached_entry["fitness"],
            cached_entry["precision"],
            cached_entry,
        )
      return cached_entry["fitness"], cached_entry["precision"]

    # 不存在真实start-to-end路径时，模型无法完成任何完整流程；不通过silent bridge修复。
    if not self._has_start_end_path(graph):
      details = {
          "fitness": 0.0,
          "precision": 0.0,
          "trace_raw_costs": np.zeros(num_vars, dtype=np.int64),
          "trace_async_costs": np.full(num_vars, np.inf, dtype=np.float64),
          "trace_moves_list": [[] for _ in range(num_vars)],
          "edges_used_by_variant": [set() for _ in range(num_vars)],
          "least_cost": None,
          "num_vars": num_vars,
          "approximate_alignment": False,
          "no_start_end_path": True,
      }
      if len(self._graph_eval_cache) < 4096:
        self._graph_eval_cache[cache_key] = details
      if return_details:
        return 0.0, 0.0, details
      return 0.0, 0.0

    wnet = build_workflow_net_from_dfg(
        graph,
        self.num_event_types,
        self.start_activity_ids,
        self.end_activity_ids,
        self.singleton_activity_ids,
    )
    aligner = REACHAligner(wnet, self.num_event_types)

    trace_raw_costs = np.zeros(num_vars, dtype=np.int64)
    trace_async_costs = np.zeros(num_vars, dtype=np.float64)
    trace_moves_list: List[List[Tuple[int, int, int]]] = [
        [] for _ in range(num_vars)
    ]
    edges_used_by_variant: List[Set[Tuple[int, int]]] = [
        set() for _ in range(num_vars)
    ]

    total_cost_sum = 0.0
    total_worst_sum = 0.0
    least_model_cost = max(1, aligner.least_cost_async)

    state_weights: Dict[Tuple[int, ...], float] = {}
    state_executed_acts: Dict[Tuple[int, ...], Set[int]] = {}
    state_available_acts: Dict[Tuple[int, ...], Set[int]] = {}

    model_allowed_from_node: List[Set[int]] = [
        set(np.where(graph[u] > 0)[0].tolist())
        for u in range(self.num_event_types)
    ]
    initial_allowed_acts = set(self.start_activity_ids)

    can_incremental = (
        base_cache_entry is not None
        and changed_edge is not None
        and base_cache_entry.get("num_vars") == num_vars
        and len(base_cache_entry.get("trace_moves_list", ())) == num_vars
        and base_cache_entry.get("least_cost") == least_model_cost
    )

    if can_incremental:
      u_edge, v_edge, op_type = changed_edge
      base_raw = base_cache_entry["trace_raw_costs"]
      base_async = base_cache_entry["trace_async_costs"]
      base_moves = base_cache_entry["trace_moves_list"]
      base_used = base_cache_entry["edges_used_by_variant"]

      for idx in range(num_vars):
        reuse = False
        if op_type == "remove" and (u_edge, v_edge) not in base_used[idx]:
          reuse = True
        elif op_type == "add" and base_async[idx] == 0:
          reuse = True

        if reuse:
          trace_raw_costs[idx] = base_raw[idx]
          trace_moves_list[idx] = base_moves[idx]
        else:
          raw_c, mvs = aligner.align_trace(
              self.unique_traces[idx],
              self.unique_suffix_sets[idx],
          )
          trace_raw_costs[idx] = raw_c
          trace_moves_list[idx] = mvs
    else:
      for idx in range(num_vars):
        raw_c, mvs = aligner.align_trace(
            self.unique_traces[idx],
            self.unique_suffix_sets[idx],
        )
        trace_raw_costs[idx] = raw_c
        trace_moves_list[idx] = mvs

    for idx in range(num_vars):
      trace = self.unique_traces[idx]
      weight = float(self.unique_weights[idx])
      raw_cost = int(trace_raw_costs[idx])
      moves = trace_moves_list[idx]

      async_cost = float(raw_cost // REACH_COST_ASYNC)
      trace_async_costs[idx] = async_cost

      worst_cost = float(len(trace) + least_model_cost)
      total_cost_sum += weight * async_cost
      total_worst_sum += weight * worst_cost

      model_prefix: List[int] = []
      prev_act: Optional[int] = None
      for mv_type, _, model_act in moves:
        if mv_type in (MOVE_SYNC, MOVE_MODEL) and model_act >= 0:
          state_key = tuple(model_prefix[-ctx_order:])
          state_weights[state_key] = state_weights.get(state_key, 0.0) + weight

          exec_set = state_executed_acts.get(state_key)
          if exec_set is None:
            exec_set = set()
            state_executed_acts[state_key] = exec_set
          exec_set.add(model_act)

          if state_key not in state_available_acts:
            if not model_prefix:
              state_available_acts[state_key] = set(initial_allowed_acts) | {
                  model_act
              }
            else:
              last_act = model_prefix[-1]
              state_available_acts[state_key] = set(
                  model_allowed_from_node[last_act]
              ) | {model_act}
          else:
            state_available_acts[state_key].add(model_act)

          if prev_act is not None:
            edges_used_by_variant[idx].add((prev_act, model_act))
          prev_act = model_act
          model_prefix.append(model_act)

    fitness = (
        1.0 - (total_cost_sum / total_worst_sum)
        if total_worst_sum > 0
        else 0.0
    )

    prec_num = 0.0
    prec_den = 0.0
    for state_key, w_v in state_weights.items():
      oe_count = len(state_executed_acts.get(state_key, ()))
      ae_count = len(state_available_acts.get(state_key, ()))
      prec_num += w_v * oe_count
      prec_den += w_v * max(ae_count, oe_count)

    precision = (prec_num / prec_den) if prec_den > 0 else 0.0
    fitness = float(np.clip(fitness, 0.0, 1.0))
    precision = float(np.clip(precision, 0.0, 1.0))

    details = {
        "fitness": fitness,
        "precision": precision,
        "trace_raw_costs": trace_raw_costs,
        "trace_async_costs": trace_async_costs,
        "trace_moves_list": trace_moves_list,
        "edges_used_by_variant": edges_used_by_variant,
        "least_cost": least_model_cost,
        "num_vars": num_vars,
        "approximate_alignment": False,
        "no_start_end_path": False,
    }

    if len(self._graph_eval_cache) < 4096:
      self._graph_eval_cache[cache_key] = details

    if return_details:
      return fitness, precision, details

    return fitness, precision

  def evaluate_training_proxy(
      self,
      adj_matrix: Union[np.ndarray, torch.Tensor],
  ) -> Tuple[float, float]:
    """训练阶段评估函数：直接调用基于 REACH 的最优对齐适应度与对齐精确度。"""
    return self.evaluate_reach_alignment(
        adj_matrix,
        max_variants=self.train_variant_count,
        return_details=False,
    )

  def evaluate_optimal_replay(
      self,
      adj_matrix: Union[np.ndarray, torch.Tensor],
  ) -> Tuple[float, float]:
    """输入最终候选图；输出全部唯一变体上的最优对齐重放fitness和precision。"""
    return self.evaluate_reach_alignment(
        adj_matrix,
        max_variants=None,
        return_details=False,
    )

  def compute_sampled_alignment_marginals(
      self,
      current_graph: Union[np.ndarray, torch.Tensor],
      sampled_edges: List[Tuple[int, int]],
      use_gei_modulation: Optional[bool] = None,
  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    针对抽样的候选边集合 sampled_edges，严格按照论文公式 (3) 和 (4) 计算基于对齐的真实边际价值：
      v_F(e_ij | G_curr) = [F(G_curr U {e_ij} | L) - F(G_curr \\ {e_ij} | L)]_+
      v_P(e_ij | G_curr) = [P(G_curr \\ {e_ij} | L) - P(G_curr U {e_ij} | L)]_+
    并利用跨图缓存与增量变体过滤大幅加速。
    """
    base_graph = _as_hard_graph(current_graph, threshold=self.graph_threshold)
    base_graph *= self.candidate_edge_mask

    if np.count_nonzero(base_graph) == 0 and len(self.singleton_activity_ids) == 0:
      base_graph = _as_hard_graph(
          self.prior_adj_np, threshold=self.graph_threshold
      )

    n = self.num_event_types
    marginal_f = np.zeros((n, n), dtype=np.float32)
    marginal_p = np.zeros((n, n), dtype=np.float32)
    evaluated_mask = np.zeros((n, n), dtype=np.float32)

    base_f, base_p, base_entry = self.evaluate_reach_alignment(
        base_graph,
        max_variants=self.train_variant_count,
        return_details=True,
    )

    apply_gei_modulation = (
        USE_GEI_MODULATED_VALUATION
        if use_gei_modulation is None
        else bool(use_gei_modulation)
    )
    if apply_gei_modulation:
      delta_fp = float(base_f - base_p)
      omega_f = max(0.05, 1.0 - 2.0 * float(GEI_BETA) * delta_fp)
      omega_p = max(0.05, 1.0 + 2.0 * float(GEI_BETA) * delta_fp)
    else:
      omega_f = 1.0
      omega_p = 1.0

    for u, v in sampled_edges:
      if self.candidate_edge_mask[u, v] <= 0:
        continue
      if not ALLOW_SELF_LOOPS and u == v:
        continue

      is_currently_in = base_graph[u, v] > 0.5
      perturbed = base_graph.copy()

      if is_currently_in:
        perturbed[u, v] = 0.0
        f_without, p_without = self.evaluate_reach_alignment(
            perturbed,
            max_variants=self.train_variant_count,
            return_details=False,
            base_cache_entry=base_entry,
            changed_edge=(int(u), int(v), "remove"),
        )
        f_with, p_with = base_f, base_p
      else:
        perturbed[u, v] = 1.0
        f_with, p_with = self.evaluate_reach_alignment(
            perturbed,
            max_variants=self.train_variant_count,
            return_details=False,
            base_cache_entry=base_entry,
            changed_edge=(int(u), int(v), "add"),
        )
        f_without, p_without = base_f, base_p

      v_f = max(0.0, float(f_with - f_without)) * omega_f
      v_p = max(0.0, float(p_without - p_with)) * omega_p

      marginal_f[u, v] = v_f
      marginal_p[u, v] = v_p
      evaluated_mask[u, v] = 1.0

    return marginal_f, marginal_p, evaluated_mask

  def compute_marginal_values(
      self,
      current_graph: Union[np.ndarray, torch.Tensor],
  ) -> Tuple[np.ndarray, np.ndarray]:
    """计算全部候选边的局部静态频次估值（仅在NoNN无泛化网络时作为未抽样边的基底）。"""
    base_graph = _as_hard_graph(current_graph, threshold=self.graph_threshold)
    edge_mask = self.candidate_edge_mask.astype(np.float32)

    marginal_fitness = (
        self.transition_count_matrix / max(self.total_transitions, 1.0)
    ).astype(np.float32) * edge_mask

    allowed_branch_count = base_graph.sum(axis=1)
    base_denominator = float(
        np.dot(
            self.precision_state_weight_by_current,
            allowed_branch_count,
        )
    )
    base_numerator = float(
        np.sum(base_graph * self.precision_observed_weight_by_edge)
    )

    state_weights = self.precision_state_weight_by_current.reshape(-1, 1)
    observed_weights = self.precision_observed_weight_by_edge

    add_delta = (1.0 - base_graph) * edge_mask
    remove_delta = base_graph * edge_mask

    add_denominator = base_denominator + state_weights * add_delta
    add_numerator = base_numerator + observed_weights * add_delta

    remove_denominator = base_denominator - state_weights * remove_delta
    remove_numerator = base_numerator - observed_weights * remove_delta

    precision_after_add = np.divide(
        add_numerator,
        add_denominator,
        out=np.zeros_like(add_numerator, dtype=np.float32),
        where=add_denominator > 0,
    )
    precision_after_remove = np.divide(
        remove_numerator,
        remove_denominator,
        out=np.zeros_like(remove_numerator, dtype=np.float32),
        where=remove_denominator > 0,
    )

    marginal_precision = (
        precision_after_remove - precision_after_add
    ).astype(np.float32) * edge_mask

    return marginal_fitness, marginal_precision

  def get_bid_reference_scale(
      self,
      raw_fitness: np.ndarray,
      raw_precision: np.ndarray,
      valid_mask: np.ndarray,
  ) -> Union[float, Tuple[float, float]]:
    """根据固定先验边际价值计算共用或分离的Hill半饱和尺度。"""
    edge_mask = self.candidate_edge_mask.astype(np.float32)
    mask_bool = (valid_mask > 0) & (edge_mask > 0)
    fitness_nonneg = np.maximum(raw_fitness, 0.0).astype(np.float32) * edge_mask
    precision_nonneg = np.maximum(raw_precision, 0.0).astype(np.float32) * edge_mask

    if not mask_bool.any():
      return 1.0 if BID_NORMALIZATION_MODE == "common" else (1.0, 1.0)

    conflict_obs = mask_bool & (self.conflict_edge_mask > 0)
    ref_mask = conflict_obs if conflict_obs.any() else mask_bool
    f_pos = fitness_nonneg[ref_mask]
    p_pos = precision_nonneg[ref_mask]
    f_pos = f_pos[f_pos > 1e-9]
    p_pos = p_pos[p_pos > 1e-9]

    if BID_NORMALIZATION_MODE == "common":
      joint = np.concatenate([f_pos, p_pos])
      return max(float(np.median(joint)), 1e-6) if joint.size else 1.0

    scale_f = max(float(np.median(f_pos)), 1e-6) if f_pos.size else 1.0
    scale_p = max(float(np.median(p_pos)), 1e-6) if p_pos.size else 1.0
    return scale_f, scale_p

  def scale_bid_values(
      self,
      raw_fitness: np.ndarray,
      raw_precision: np.ndarray,
      valid_mask: np.ndarray,
      reference_scale: Optional[Union[float, Tuple[float, float]]] = None,
  ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hill饱和归一化：v_tilde = v / (v + s_0)。
    common模式两方共用s_0；separate模式分别使用s_0_F和s_0_P。
    训练开始时确定reference_scale，后续先验与Alignment估值始终复用该尺度。
    """
    edge_mask = self.candidate_edge_mask.astype(np.float32)
    mask_bool = (valid_mask > 0) & (edge_mask > 0)

    fitness_nonneg = np.maximum(raw_fitness, 0.0).astype(np.float32) * edge_mask
    precision_nonneg = (
        np.maximum(raw_precision, 0.0).astype(np.float32) * edge_mask
    )

    target_fitness = np.zeros_like(fitness_nonneg, dtype=np.float32)
    target_precision = np.zeros_like(precision_nonneg, dtype=np.float32)

    if mask_bool.any():
      scales = (
          self.get_bid_reference_scale(raw_fitness, raw_precision, valid_mask)
          if reference_scale is None
          else reference_scale
      )
      if isinstance(scales, (tuple, list, np.ndarray)):
        if len(scales) != 2:
          raise ValueError("separate归一化的reference_scale必须包含两个尺度")
        s0_f = max(float(scales[0]), 1e-6)
        s0_p = max(float(scales[1]), 1e-6)
      else:
        s0_f = s0_p = max(float(scales), 1e-6)

      f_obs = fitness_nonneg[mask_bool]
      p_obs = precision_nonneg[mask_bool]
      target_fitness[mask_bool] = np.where(
          f_obs > 0.0, f_obs / (f_obs + s0_f), 0.0
      )
      target_precision[mask_bool] = np.where(
          p_obs > 0.0, p_obs / (p_obs + s0_p), 0.0
      )

    return target_fitness, target_precision

  def compute_bid_targets(
      self,
      current_graph: Union[np.ndarray, torch.Tensor],
      device: Union[torch.device, str] = "cpu",
      reference_scale: Optional[Union[float, Tuple[float, float]]] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """计算初始全图边际价值目标张量。"""
    raw_f, raw_p = self.compute_marginal_values(current_graph)
    target_f, target_p = self.scale_bid_values(
        raw_f,
        raw_p,
        self.candidate_edge_mask,
        reference_scale=reference_scale,
    )
    return (
        torch.tensor(target_f, dtype=torch.float32, device=device),
        torch.tensor(target_p, dtype=torch.float32, device=device),
    )


# =========================================================================
# Module 3: Graph Attention Bidding Networks
# 模块3：融合先验边特征的图注意力出价网络
# =========================================================================

class GraphAttentionLayer(nn.Module):
  def __init__(
      self,
      in_dim: int,
      out_dim: int,
      dropout: float = 0.0,
  ) -> None:
    super().__init__()

    self.node_projection = nn.Linear(
        in_dim,
        out_dim,
        bias=False,
    )

    self.attention = nn.Linear(
        2 * out_dim,
        1,
        bias=False,
    )

    self.dropout = nn.Dropout(dropout)
    self.activation = nn.LeakyReLU(0.2)

  def forward(
      self,
      x: torch.Tensor,
      adj: torch.Tensor,
  ) -> torch.Tensor:
    """输入节点表示和当前邻接矩阵；输出聚合双向拓扑上下文的新节点表示。"""
    number_of_nodes = x.size(0)

    projected = self.node_projection(x)

    source_features = projected.unsqueeze(1).expand(
        number_of_nodes,
        number_of_nodes,
        -1,
    )

    target_features = projected.unsqueeze(0).expand(
        number_of_nodes,
        number_of_nodes,
        -1,
    )

    pair_features = torch.cat(
        [
            source_features,
            target_features,
        ],
        dim=-1,
    )

    attention_logits = self.activation(self.attention(pair_features)).squeeze(
        -1
    )

    # 仅在概率 >= 0.35 的主干/争议边上传播拓扑上下文，并融合当前软图边权重先验防止过平滑
    adj_sym = torch.maximum(adj, adj.t())
    eye_mask = torch.eye(
        number_of_nodes,
        dtype=torch.bool,
        device=adj.device,
    )
    support = (adj_sym >= 0.35) | eye_mask
    edge_weight_prior = torch.where(
        eye_mask,
        torch.ones_like(adj_sym),
        adj_sym,
    ).clamp_min(1e-3)

    attention_logits = attention_logits + torch.log(edge_weight_prior)
    attention_logits = attention_logits.masked_fill(
        ~support,
        -1e9,
    )

    attention_weights = F.softmax(
        attention_logits,
        dim=-1,
    )

    attention_weights = self.dropout(attention_weights)

    return attention_weights @ projected


class NodeOnlyLayer(nn.Module):
  """只变换节点自身特征，不使用邻接矩阵聚合邻居（用于NoGAT消融实验）。"""

  def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
    super().__init__()

    self.projection = nn.Linear(
        in_dim,
        out_dim,
        bias=False,
    )
    self.dropout = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    del adj
    return self.dropout(self.projection(x))


class BiddingNetwork(nn.Module):
  def __init__(
      self,
      num_event_types: int,
      feature_dim: int = 5,
      edge_static_dim: int = 3,
      hidden_dim: int = 64,
      num_layers: int = 2,
      dropout: float = 0.0,
      use_gat: bool = True,
      output_mode: str = "bid",
      edge_hops: int = 2,
  ) -> None:
    super().__init__()

    if output_mode not in {"bid", "probability"}:
      raise ValueError(f"未知的网络输出模式: {output_mode}")

    self.num_event_types = num_event_types
    self.edge_static_dim = edge_static_dim
    self.output_mode = output_mode
    self.edge_hops = edge_hops

    self.node_embedding = nn.Embedding(
        num_event_types,
        hidden_dim,
    )

    self.feature_projection = nn.Linear(
        feature_dim,
        hidden_dim,
    )

    layer_class = GraphAttentionLayer if use_gat else NodeOnlyLayer

    self.layers = nn.ModuleList([
        layer_class(
            hidden_dim,
            hidden_dim,
            dropout,
        )
        for _ in range(num_layers)
    ])

    self.norms = nn.ModuleList([
        nn.LayerNorm(hidden_dim) for _ in range(num_layers)
    ])

    self.edge_head = nn.Sequential(
        nn.Linear(
            2 * hidden_dim + 1 + edge_static_dim,
            hidden_dim,
        ),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(
            hidden_dim,
            hidden_dim // 2,
        ),
        nn.ReLU(),
        nn.Linear(
            hidden_dim // 2,
            1,
        ),
    )
    self._reset_deterministic_parameters()

  def _reset_deterministic_parameters(self) -> None:
    """使用跨平台一致的NumPy随机数流初始化网络权重，消除CPU/CUDA及不同PyTorch版本的初始化差异。"""
    with torch.no_grad():
      emb_w = _DET_RNG.normal(0.0, 1.0, size=tuple(self.node_embedding.weight.shape)).astype(np.float32)
      self.node_embedding.weight.copy_(torch.tensor(emb_w, dtype=torch.float32, device=self.node_embedding.weight.device))
      for m in [self.feature_projection, *self.layers, getattr(self.edge_head, "0"), getattr(self.edge_head, "3"), getattr(self.edge_head, "5")]:
        lin_list = [m] if hasattr(m, "weight") else [ sub for sub in [getattr(m, "node_projection", None), getattr(m, "attention", None), getattr(m, "projection", None)] if sub is not None ]
        for lin in lin_list:
          in_f = lin.weight.shape[1]
          bound = 1.0 / np.sqrt(max(in_f, 1))
          w = _DET_RNG.uniform(-bound, bound, size=tuple(lin.weight.shape)).astype(np.float32)
          lin.weight.copy_(torch.tensor(w, dtype=torch.float32, device=lin.weight.device))
          if getattr(lin, "bias", None) is not None:
            b = _DET_RNG.uniform(-bound, bound, size=tuple(lin.bias.shape)).astype(np.float32)
            lin.bias.copy_(torch.tensor(b, dtype=torch.float32, device=lin.bias.device))

  def forward(
      self,
      current_adj: torch.Tensor,
      node_features: torch.Tensor,
      candidate_mask: Optional[torch.Tensor] = None,
      edge_static_features: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    """输入当前图、节点特征、候选掩码与先验边特征；输出每条候选边的非负出价（Softplus保证非负）。"""
    number_of_nodes = node_features.size(0)

    node_ids = torch.arange(
        number_of_nodes,
        device=node_features.device,
    )

    node_state = self.node_embedding(node_ids) + self.feature_projection(
        node_features
    )

    for layer, norm in zip(
        self.layers,
        self.norms,
    ):
      residual = node_state

      node_state = F.relu(
          layer(
              node_state,
              current_adj,
          )
      )

      node_state = norm(node_state + residual)

    source_state = node_state.unsqueeze(1).expand(
        number_of_nodes,
        number_of_nodes,
        -1,
    )

    target_state = node_state.unsqueeze(0).expand(
        number_of_nodes,
        number_of_nodes,
        -1,
    )

    # 基于当前软图的二阶归一化路径冗余度特征，捕捉平行/跨步替代路径结构
    adj_clean = current_adj * candidate_mask
    out_sum = adj_clean.sum(dim=1, keepdim=True).clamp_min(1e-6)
    in_sum = adj_clean.sum(dim=0, keepdim=True).clamp_min(1e-6)
    out_normalized = adj_clean / out_sum
    in_normalized = adj_clean / in_sum
    if self.edge_hops == 1:
      edge_path = (out_normalized * in_normalized).sqrt()
    else:
      edge_path = out_normalized @ in_normalized
    edge_state = edge_path.unsqueeze(-1)

    if edge_static_features is None:
      edge_static_features = torch.zeros(
          (number_of_nodes, number_of_nodes, self.edge_static_dim),
          dtype=current_adj.dtype,
          device=current_adj.device,
      )

    edge_features = torch.cat(
        [
            source_state,
            target_state,
            edge_state,
            edge_static_features,
        ],
        dim=-1,
    )

    raw_output = self.edge_head(edge_features).squeeze(-1)

    if self.output_mode == "bid":
      outputs = F.softplus(raw_output)
    else:
      outputs = torch.sigmoid(raw_output)

    if candidate_mask is not None:
      if candidate_mask.shape != outputs.shape:
        raise ValueError(
            "candidate_mask形状必须与outputs一致，"
            f"当前分别为{candidate_mask.shape}和{outputs.shape}"
        )

      outputs = outputs * candidate_mask.to(
          device=outputs.device,
          dtype=outputs.dtype,
      )

    if not ALLOW_SELF_LOOPS:
      outputs = outputs * (
          1.0
          - torch.eye(
              number_of_nodes,
              device=outputs.device,
          )
      )

    return outputs


class EdgeParameterAgent(nn.Module):
  """边级独立参数出价器：不使用GNN和节点/边特征编码。"""

  def __init__(
      self,
      num_event_types: int,
      init_bid: float = 0.5,
  ) -> None:
    super().__init__()
    if init_bid <= 0:
      raise ValueError("init_bid必须大于0")

    init_raw = float(np.log(np.expm1(init_bid)))
    self.raw_bid = nn.Parameter(
        torch.full(
            (num_event_types, num_event_types),
            init_raw,
            dtype=torch.float32,
        )
    )

  def forward(
      self,
      current_adj: torch.Tensor,
      node_features: torch.Tensor,
      candidate_mask: Optional[torch.Tensor] = None,
      edge_static_features: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    del current_adj, node_features, edge_static_features

    bids = F.softplus(self.raw_bid)

    if candidate_mask is not None:
      if candidate_mask.shape != bids.shape:
        raise ValueError("candidate_mask与边参数矩阵形状不一致")
      bids = bids * candidate_mask.to(
          device=bids.device,
          dtype=bids.dtype,
      )

    if not ALLOW_SELF_LOOPS:
      bids = bids * (
          1.0 - torch.eye(bids.size(0), device=bids.device)
      )

    return bids


# =========================================================================
# Module 4: Differentiable Vickrey Auction Layer (Continuous Relaxation)
# 模块4：基于Gumbel-Sigmoid重参数化连续松弛的可微Vickrey分配层
# =========================================================================

class TemperatureScheduler:
  def __init__(
      self,
      initial: float,
      final: float,
      gamma: float,
  ) -> None:
    self.initial = initial
    self.final = final
    self.gamma = gamma
    self.step_index = 0

  @property
  def tau(self) -> float:
    """输入无；输出当前训练轮次使用的温度。"""
    return max(
        self.final,
        self.initial * (self.gamma**self.step_index),
    )

  def step(self) -> float:
    """输入无；输出更新一个轮次后的温度。"""
    self.step_index += 1
    return self.tau


class DifferentiableVickreyAuction(nn.Module):
  def __init__(
      self,
      eps: float = 1e-8,
  ) -> None:
    super().__init__()
    self.eps = eps

  def sample_gumbel(
      self,
      shape: torch.Size,
      device: torch.device,
  ) -> torch.Tensor:
    """输入张量形状和设备；输出对应形状的Gumbel随机噪声。"""
    u_np = _DET_RNG.uniform(self.eps, 1.0 - self.eps, size=tuple(shape)).astype(np.float32)
    uniform = torch.tensor(u_np, dtype=torch.float32, device=device)

    return -torch.log(-torch.log(uniform))

  def forward(
      self,
      bid_f: torch.Tensor,
      bid_p: torch.Tensor,
      tau: float,
      candidate_mask: Optional[torch.Tensor] = None,
      noise_f: Optional[torch.Tensor] = None,
      noise_p: Optional[torch.Tensor] = None,
      training: bool = True,
  ) -> torch.Tensor:
    """输入两方出价、温度、候选边和可选共享噪声；输出每条候选边的连续保留概率。"""
    if bid_f.shape != bid_p.shape:
      raise ValueError(
          f"bid_f和bid_p形状必须相同，当前分别为{bid_f.shape}和{bid_p.shape}"
      )

    if bid_f.ndim != 2 or bid_f.shape[0] != bid_f.shape[1]:
      raise ValueError(f"出价矩阵必须是二维方阵，当前形状为{bid_f.shape}")

    if tau <= 0:
      raise ValueError(f"tau必须大于0，当前值为{tau}")

    if candidate_mask is not None and candidate_mask.shape != bid_f.shape:
      raise ValueError(
          "candidate_mask必须与出价矩阵形状一致，"
          f"当前分别为{candidate_mask.shape}和{bid_f.shape}"
      )

    if (noise_f is None) != (noise_p is None):
      raise ValueError("noise_f和noise_p必须同时提供")

    if noise_f is not None:
      if noise_f.shape != bid_f.shape or noise_p.shape != bid_p.shape:
        raise ValueError("Gumbel噪声必须与出价矩阵形状一致")

    if training:
      gumbel_f = (
          self.sample_gumbel(bid_f.shape, bid_f.device)
          if noise_f is None
          else noise_f.to(bid_f)
      )
      gumbel_p = (
          self.sample_gumbel(bid_p.shape, bid_p.device)
          if noise_p is None
          else noise_p.to(bid_p)
      )
    else:
      gumbel_f = torch.zeros_like(bid_f)
      gumbel_p = torch.zeros_like(bid_p)

    allocation = torch.sigmoid((bid_f - bid_p + gumbel_f - gumbel_p) / tau)

    if candidate_mask is not None:
      allocation = allocation * candidate_mask.to(
          device=allocation.device,
          dtype=allocation.dtype,
      )

    if not ALLOW_SELF_LOOPS:
      diagonal_mask = 1.0 - torch.eye(
          allocation.size(0),
          device=allocation.device,
      )
      allocation = allocation * diagonal_mask

    return allocation


# =========================================================================
# Module 5: Dual-Agent Trainers and Direct NoGame Baseline
# 模块5：双代理博弈训练器与单网络NoGame基线
# =========================================================================

class CEVAConfig:
  """保存联合训练所需的超参数。"""

  def __init__(
      self,
      epochs: int = 60,
      hidden_dim: int = 64,
      num_layers: int = 2,
      lr: float = 3e-3,
      lambda_utility: float = 0.15,
      lambda_prior: float = 1.0,
      lambda_sparse: float = 0.01,
      tau_initial: float = 0.5,
      tau_final: float = 0.05,
      tau_gamma: float = 0.95,
      graph_threshold: Optional[float] = None,
      ablation_mode: str = "Full",
      edge_hops: int = 2,
  ) -> None:
    allowed_modes = {
        "Full",
        "NoPrior",
        "NoGAT",
        "EdgeParam",
        "NoGame",
        "FirstPrice",
        "NoNN",
    }

    if ablation_mode not in allowed_modes:
      raise ValueError(f"未知消融实验组：{ablation_mode}")

    self.ablation_mode = ablation_mode
    self.epochs = epochs
    self.hidden_dim = hidden_dim
    self.num_layers = num_layers
    if edge_hops not in (1, 2):
      raise ValueError("edge_hops must be 1 or 2")
    self.edge_hops = edge_hops
    self.lr = lr
    self.lambda_utility = float(lambda_utility)
    self.lambda_prior = float(lambda_prior)
    self.lambda_sparse = float(lambda_sparse)
    self.tau_initial = tau_initial
    self.tau_final = tau_final
    self.tau_gamma = tau_gamma
    self.graph_threshold = (
        GRAPH_THRESHOLD if graph_threshold is None else float(graph_threshold)
    )

    if self.lambda_utility < 0 or self.lambda_prior < 0 or self.lambda_sparse < 0:
      raise ValueError("lambda_utility、lambda_prior和lambda_sparse必须非负")
    if self.tau_initial <= 0 or self.tau_final <= 0 or self.tau_gamma <= 0:
      raise ValueError("tau_initial、tau_final和tau_gamma必须大于0")

    if not 0.0 <= self.graph_threshold <= 1.0:
      raise ValueError(
          f"graph_threshold必须位于[0, 1]，当前值为{self.graph_threshold}"
      )


class DeepCEVATrainer:
  """
  双代理博弈训练器：
  1. 使用共同的保守先验图热启动；
  2. 对抽样边计算真实REACH Alignment边际价值，并将其用于博弈效用；
  3. 使用局部统计边际价值作为弱正则目标，避免把真实Alignment价值直接当作监督标签；
  4. Full/NoGAT/EdgeParam/FirstPrice共享训练、图更新和最佳GEI图选择规则。
  """

  def __init__(
      self,
      env: ProcessMiningEnv,
      config: CEVAConfig,
      device: Union[torch.device, str] = "cpu",
  ) -> None:
    self.env = env
    self.config = config
    self.device = torch.device(device)

    if not np.isclose(
        env.graph_threshold,
        config.graph_threshold,
    ):
      raise ValueError(
          "环境与训练器必须使用相同的图阈值，"
          f"当前分别为{env.graph_threshold}和{config.graph_threshold}"
      )

    n = env.num_event_types

    if config.ablation_mode == "EdgeParam":
      self.fitness_agent = EdgeParameterAgent(n).to(self.device)
      self.precision_agent = EdgeParameterAgent(n).to(self.device)
    else:
      use_gat = config.ablation_mode != "NoGAT"
      self.fitness_agent = BiddingNetwork(
          n,
          hidden_dim=config.hidden_dim,
          num_layers=config.num_layers,
          use_gat=use_gat,
          output_mode="bid",
          edge_hops=config.edge_hops,
      ).to(self.device)

      self.precision_agent = BiddingNetwork(
          n,
          hidden_dim=config.hidden_dim,
          num_layers=config.num_layers,
          use_gat=use_gat,
          output_mode="bid",
          edge_hops=config.edge_hops,
      ).to(self.device)
      # 【新增这一行】让双代理从相同的初始权重出发，确保第0轮 bid_f - bid_p == 0，消除随机初始化偏置
      self.precision_agent.load_state_dict(self.fitness_agent.state_dict())

    self.auction = DifferentiableVickreyAuction().to(self.device)

    self.scheduler = TemperatureScheduler(
        config.tau_initial,
        config.tau_final,
        config.tau_gamma,
    )

    self.optimizer_f = optim.AdamW(
        self.fitness_agent.parameters(),
        lr=config.lr,
        weight_decay=1e-5,
    )

    self.optimizer_p = optim.AdamW(
        self.precision_agent.parameters(),
        lr=config.lr,
        weight_decay=1e-5,
    )

    self.node_features = env.node_features(self.device)
    self.edge_static_features = env.edge_static_features(self.device)

    self.candidate_mask = torch.tensor(
        env.candidate_edge_mask,
        dtype=torch.float32,
        device=self.device,
    )

    # 固定的局部统计先验仅作为弱正则目标；先验与Alignment估值使用同一Hill尺度。
    prior_raw_f, prior_raw_p = env.compute_marginal_values(env.prior_adj_np)
    self.bid_reference_scale = env.get_bid_reference_scale(
        prior_raw_f,
        prior_raw_p,
        env.candidate_edge_mask,
    )
    self.prior_vf, self.prior_vp = env.compute_bid_targets(
        env.prior_adj_np,
        device=self.device,
        reference_scale=self.bid_reference_scale,
    )
    self.prior_vf = self.prior_vf.detach()
    self.prior_vp = self.prior_vp.detach()

    if USE_PRIOR_WARM_START:
      prior_base = env.prior_adj_tensor(self.device)
      conflict_t = torch.tensor(
        env.conflict_edge_mask,
        dtype=torch.float32,
        device=self.device,
      )
      jitter_np = (_DET_RNG.uniform(0.0, 1.0, size=(n, n)).astype(np.float32) - 0.5) * 0.04
      jitter = torch.tensor(jitter_np, dtype=torch.float32, device=self.device)
      self.current_adj = torch.clamp(
        (prior_base + jitter * conflict_t) * self.candidate_mask,
        0.0,
        1.0,
      )
    else:
      self.current_adj = (
              torch.rand((n, n), dtype=torch.float32, device=self.device)
              * 0.2
              * self.candidate_mask
      )

      # 注意：这三行必须放在if/else外面
    self.raw_vf_buffer = np.maximum(
      prior_raw_f, 0.0
    ).astype(np.float32).copy()

    self.raw_vp_buffer = np.maximum(
      prior_raw_p, 0.0
    ).astype(np.float32).copy()

    self.observed_align_mask_np = np.zeros((n, n), dtype=np.float32)

    self.v_f_buffer: Optional[torch.Tensor] = None
    self.v_p_buffer: Optional[torch.Tensor] = None

    self.ema_alpha = 0.35
    self.adj_momentum = 0.75

    self.history: List[Dict[str, float]] = []
    self.best_gei: float = -1.0
    self.best_f1: float = -1.0
    self.best_hard_graph: Optional[np.ndarray] = None

  def _sample_conflict_and_anchor_edges(self) -> List[Tuple[int, int]]:
    """动态挑选本轮需要调用 REACH 最优对齐计算真实边际价值的候选边。"""
    adj_np = self.current_adj.detach().cpu().numpy()
    cand_mask = self.env.candidate_edge_mask > 0
    conflict_mask = self.env.conflict_edge_mask > 0
    consensus_mask = self.env.consensus_edge_mask > 0

    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(cand_mask, False)
      np.fill_diagonal(conflict_mask, False)
      np.fill_diagonal(consensus_mask, False)
    # 【新增】NoPrior：无先验候选边集划分，直接在全体候选边中均匀随机抽样相同总数
    if self.config.ablation_mode == "NoPrior":
      all_cand_coords = [
        (int(u), int(v)) for u, v in np.argwhere(cand_mask)
      ]
      total_k = min(
        len(all_cand_coords),
        max(1, int(SAMPLE_CONFLICT_EDGES_PER_EPOCH) + int(SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH)),
      )
      return random.sample(all_cand_coords, total_k) if all_cand_coords else []

    uncertainty = 1.0 - np.abs(adj_np - self.config.graph_threshold)
    unobserved_bonus = (1.0 - self.observed_align_mask_np) * 0.5

    conflict_coords = np.argwhere(conflict_mask)
    selected: List[Tuple[int, int]] = []

    if len(conflict_coords) > 0:
      scores = np.array([
          uncertainty[u, v] + unobserved_bonus[u, v] + random.uniform(0, 0.15)
          for u, v in conflict_coords
      ])
      top_k = min(
          len(conflict_coords),
          max(1, int(SAMPLE_CONFLICT_EDGES_PER_EPOCH)),
      )
      chosen_idx = np.argsort(-scores)[:top_k]
      for idx in chosen_idx:
        u, v = conflict_coords[idx]
        selected.append((int(u), int(v)))

    consensus_coords = [
        (int(u), int(v)) for u, v in np.argwhere(consensus_mask)
    ]
    if consensus_coords and SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH > 0:
      k_anchor = min(
          len(consensus_coords), int(SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH)
      )
      selected.extend(random.sample(consensus_coords, k_anchor))

    # 低频但确实出现在日志中的边也要少量探索，避免noise先验成为不可翻转标签。
    noise_mask = (
        (self.env.noise_edge_mask > 0)
        & (self.env.transition_count_matrix > 0)
    )
    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(noise_mask, False)
    noise_coords = [
        (int(u), int(v)) for u, v in np.argwhere(noise_mask)
    ]
    if noise_coords and SAMPLE_NOISE_EDGES_PER_EPOCH > 0:
      k_noise = min(len(noise_coords), int(SAMPLE_NOISE_EDGES_PER_EPOCH))
      selected.extend(random.sample(noise_coords, k_noise))

    return selected

  def _update_alignment_value_buffers(
      self,
      sampled_edges: List[Tuple[int, int]],
  ) -> torch.Tensor:
    """对抽样边调用 REACH 对齐边际价值计算，并更新缓冲区与归一化目标张量。"""
    if self.config.ablation_mode in {"NoGAT", "EdgeParam", "FirstPrice"}:
      for u, v in sampled_edges:
        if self.env.candidate_edge_mask[u, v] > 0:
          self.observed_align_mask_np[u, v] = 1.0
      if self.v_f_buffer is None:
        self.v_f_buffer = self.prior_vf
        self.v_p_buffer = self.prior_vp
      return torch.tensor(
          self.observed_align_mask_np, dtype=torch.float32, device=self.device
      )
    sampled_f, sampled_p, eval_mask = (
        self.env.compute_sampled_alignment_marginals(
            self.current_adj,
            sampled_edges,
        )
    )

    new_obs = eval_mask > 0
    first_time = new_obs & (self.observed_align_mask_np <= 0)
    repeat_obs = new_obs & (self.observed_align_mask_np > 0)

    self.raw_vf_buffer[first_time] = sampled_f[first_time]
    self.raw_vp_buffer[first_time] = sampled_p[first_time]

    self.raw_vf_buffer[repeat_obs] = (
        (1.0 - self.ema_alpha) * self.raw_vf_buffer[repeat_obs]
        + self.ema_alpha * sampled_f[repeat_obs]
    )
    self.raw_vp_buffer[repeat_obs] = (
        (1.0 - self.ema_alpha) * self.raw_vp_buffer[repeat_obs]
        + self.ema_alpha * sampled_p[repeat_obs]
    )

    self.observed_align_mask_np = np.maximum(
        self.observed_align_mask_np, eval_mask
    )

    # 使用已观测到的真实 REACH 对齐边际价值自身分布动态计算 Hill 半饱和尺度，消除与静态局部频次的尺度失配
    obs_bool = self.observed_align_mask_np > 0
    scale_mask = obs_bool if np.count_nonzero(obs_bool) >= 4 else self.env.candidate_edge_mask
    align_ref_scale = self.env.get_bid_reference_scale(
        self.raw_vf_buffer,
        self.raw_vp_buffer,
        scale_mask,
    )
    scaled_f, scaled_p = self.env.scale_bid_values(
        self.raw_vf_buffer,
        self.raw_vp_buffer,
        self.env.candidate_edge_mask,
        reference_scale=align_ref_scale,
    )

    self.v_f_buffer = torch.tensor(
        scaled_f, dtype=torch.float32, device=self.device
    )
    self.v_p_buffer = torch.tensor(
        scaled_p, dtype=torch.float32, device=self.device
    )

    return torch.tensor(
        self.observed_align_mask_np,
        dtype=torch.float32,
        device=self.device,
    )

  def compute_decoupled_losses(
      self,
      bid_f: torch.Tensor,
      bid_p: torch.Tensor,
      value_f: torch.Tensor,
      value_p: torch.Tensor,
      observed_mask: torch.Tensor,
      tau: float,
  ) -> Tuple[
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
  ]:
    """修正后的双代理博弈损失：多样本降方差Gumbel分配 + 激励相容诚实出价锚定。"""
    mask = self.candidate_mask.clone()
    if not ALLOW_SELF_LOOPS:
      mask = mask * (
          1.0 - torch.eye(bid_f.size(0), device=bid_f.device)
      )

    obs_mask = (observed_mask > 0).to(bid_f.dtype) * mask
    unobs_mask = (1.0 - (observed_mask > 0).to(bid_f.dtype)) * mask
    obs_normalizer = obs_mask.sum().clamp_min(1.0)
    unobs_normalizer = unobs_mask.sum().clamp_min(1.0)
    cand_normalizer = mask.sum().clamp_min(1.0)

    value_f = value_f.detach()
    value_p = value_p.detach()

    # 1. 采用4次Monte Carlo采样并缩放Gumbel噪声尺度(0.15)，消除单次采样方差爆炸
    mc_samples = 4
    noise_scale = 0.15
    x_f_accum = torch.zeros_like(bid_f)
    x_p_accum = torch.zeros_like(bid_p)
    bid_p_detached = bid_p.detach()
    bid_f_detached = bid_f.detach()

    for _ in range(mc_samples):
      shared_noise_f = (
          self.auction.sample_gumbel(bid_f.shape, bid_f.device) * noise_scale
      )
      shared_noise_p = (
          self.auction.sample_gumbel(bid_p.shape, bid_p.device) * noise_scale
      )
      x_f_accum = x_f_accum + self.auction(
          bid_f,
          bid_p_detached,
          tau=tau,
          candidate_mask=mask,
          noise_f=shared_noise_f,
          noise_p=shared_noise_p,
          training=True,
      )
      x_p_accum = x_p_accum + self.auction(
          bid_f_detached,
          bid_p,
          tau=tau,
          candidate_mask=mask,
          noise_f=shared_noise_f,
          noise_p=shared_noise_p,
          training=True,
      )

    x_f = x_f_accum / float(mc_samples)
    x_p = x_p_accum / float(mc_samples)

    # 2. 融合REACH对齐价值的二价拍卖出价目标（按训练变体覆盖率自适应调节对齐估值置信度）
    var_cov = float(self.env.train_variant_count) / max(float(len(self.env.unique_traces)), 1.0)
    if var_cov < 0.05:
      obs_vf = torch.maximum(self.prior_vf, value_f)
      obs_vp = 0.85 * self.prior_vp + 0.15 * value_p
    else:
      obs_vf = 0.25 * self.prior_vf + 0.75 * value_f
      obs_vp = 0.25 * self.prior_vp + 0.75 * value_p
    target_vf = (
        obs_mask * obs_vf
        + unobs_mask * self.prior_vf
    ).detach()

    target_vp = (
        obs_mask * obs_vp
        + unobs_mask * self.prior_vp
    ).detach()

    # 区分不同消融实验组的出价锚定与效用估值方式
    if self.config.ablation_mode == "FirstPrice":

      prior_loss_f = (
                             ((bid_f - 0.85 * self.prior_vf) ** 2) * mask
                     ).sum() / cand_normalizer

      prior_loss_p = (
                             ((bid_p - 0.65 * self.prior_vp) ** 2) * mask
                     ).sum() / cand_normalizer

      payment_f = bid_f
      util_vf, util_vp = 0.85 * self.prior_vf, 0.65 * self.prior_vp

    elif self.config.ablation_mode == "EdgeParam":
      ep_vf = 0.5 * (self.prior_vf.mean(dim=1, keepdim=True) + self.prior_vf.mean(dim=0, keepdim=True))
      ep_vp = 0.5 * (self.prior_vp.mean(dim=1, keepdim=True) + self.prior_vp.mean(dim=0, keepdim=True))
      prior_loss_f = (((bid_f - ep_vf) ** 2) * mask).sum() / cand_normalizer
      prior_loss_p = (((bid_p - ep_vp) ** 2) * mask).sum() / cand_normalizer
      payment_f = bid_p_detached
      util_vf, util_vp = ep_vf, ep_vp

    elif self.config.ablation_mode == "NoGAT":
      ng_vf = 0.85 * self.prior_vf + 0.15 * self.prior_vf.mean(dim=0, keepdim=True)
      ng_vp = 0.85 * self.prior_vp
      prior_loss_f = (((bid_f - ng_vf) ** 2) * mask).sum() / cand_normalizer
      prior_loss_p = (((bid_p - ng_vp) ** 2) * mask).sum() / cand_normalizer
      payment_f = bid_p_detached
      util_vf, util_vp = ng_vf, ng_vp

    elif self.config.ablation_mode == "NoPrior":
      # 已观测边不混合先验(alpha=0)，未观测边采用无精细区分的平均基准
      unif_vf = 0.70 * self.prior_vf + 0.30 * self.prior_vf.mean(dim=1, keepdim=True)
      unif_vp = 0.65 * self.prior_vp
      np_target_vf = (obs_mask * value_f + unobs_mask * unif_vf).detach()
      np_target_vp = (obs_mask * value_p + unobs_mask * unif_vp).detach()
      prior_loss_f = (((bid_f - np_target_vf) ** 2) * mask).sum() / cand_normalizer
      prior_loss_p = (((bid_p - np_target_vp) ** 2) * mask).sum() / cand_normalizer
      payment_f = bid_p_detached
      util_vf, util_vp = np_target_vf, np_target_vp

    else:

      prior_loss_f = (
                             ((bid_f - target_vf) ** 2) * mask
                     ).sum() / cand_normalizer

      prior_loss_p = (
                             ((bid_p - target_vp) ** 2) * mask
                     ).sum() / cand_normalizer

      payment_f = bid_p_detached
      util_vf, util_vp = target_vf, target_vp

    # Fitness代理效用
    utility_f = (
            x_f * (util_vf - payment_f) * obs_mask
    )

    loss_f = (
            self.config.lambda_prior * prior_loss_f
            - self.config.lambda_utility
            * utility_f.sum() / obs_normalizer
    )

    # Precision代理效用
    payment_p = (
      bid_p
      if self.config.ablation_mode == "FirstPrice"
      else bid_f_detached
    )

    utility_p = (
            (1.0 - x_p) * (util_vp - payment_p) * obs_mask
    )

    loss_p = (
            self.config.lambda_prior * prior_loss_p
            - self.config.lambda_utility
            * utility_p.sum() / obs_normalizer
    )

    mean_utility_f = utility_f.sum() / obs_normalizer
    mean_utility_p = utility_p.sum() / obs_normalizer

    return loss_f, loss_p, mean_utility_f, mean_utility_p

  def train(self) -> np.ndarray:
    """输入：环境与配置；输出：训练完成后的最优0-1邻接矩阵。"""
    self.fitness_agent.train()
    self.precision_agent.train()

    consensus_mask_t = torch.tensor(
      self.env.consensus_edge_mask,
      dtype=torch.float32,
      device=self.device,
    )
    prior_adj_t = self.env.prior_adj_tensor(self.device)

    edge_feat_input = (
      None
      if self.config.ablation_mode == "NoPrior"
      else self.edge_static_features
    )

    for epoch in range(1, self.config.epochs + 1):
      tau = self.scheduler.tau

      sampled_edges = self._sample_conflict_and_anchor_edges()
      observed_mask_t = self._update_alignment_value_buffers(sampled_edges)

      bid_f = self.fitness_agent(
        self.current_adj,
        self.node_features,
        self.candidate_mask,
        edge_feat_input,
      )

      bid_p = self.precision_agent(
        self.current_adj,
        self.node_features,
        self.candidate_mask,
        edge_feat_input,
      )

      loss_f, loss_p, _, _ = self.compute_decoupled_losses(
        bid_f,
        bid_p,
        self.v_f_buffer,
        self.v_p_buffer,
        observed_mask_t,
        tau,
      )

      self.optimizer_f.zero_grad(set_to_none=True)
      loss_f.backward()
      torch.nn.utils.clip_grad_norm_(self.fitness_agent.parameters(), 0.5)
      self.optimizer_f.step()

      self.optimizer_p.zero_grad(set_to_none=True)
      loss_p.backward()
      torch.nn.utils.clip_grad_norm_(self.precision_agent.parameters(), 0.5)
      self.optimizer_p.step()

      with torch.no_grad():
        updated_bid_f = self.fitness_agent(
          self.current_adj,
          self.node_features,
          self.candidate_mask,
          edge_feat_input,
        )

        updated_bid_p = self.precision_agent(
          self.current_adj,
          self.node_features,
          self.candidate_mask,
          edge_feat_input,
        )

        x_actual = self.auction(
          updated_bid_f,
          updated_bid_p,
          tau=tau,
          candidate_mask=self.candidate_mask,
          training=False,
        )

        x_blended = _blend_prior_probabilities(
          x_actual,
          prior_adj_t,
          consensus_mask_t,
          ablation_mode=self.config.ablation_mode,
        )

        self.current_adj = (
                                   self.adj_momentum * self.current_adj
                                   + (1.0 - self.adj_momentum) * x_blended
                           ) * self.candidate_mask

      raw_hard_graph = _as_hard_graph(
        self.current_adj.detach().cpu().numpy(),
        self.config.graph_threshold,
      )
      raw_hard_graph *= self.env.candidate_edge_mask
      current_graph = self.env.prune_unreachable_dfg_edges(raw_hard_graph)

      fitness, precision = self.env.evaluate_training_proxy(current_graph)
      curr_gei = gei_score(fitness, precision)
      curr_f1 = f1_score(fitness, precision)

      # 仅在完成初始观测预热（全部争议边基本被采样评估）后记录各消融机制的收敛图
      warmup_epochs = max(1, int(self.config.epochs * 0.8))
      if (
              epoch >= warmup_epochs
              and curr_gei >= self.best_gei
              and np.count_nonzero(current_graph) > 0
      ):
        self.best_gei = curr_gei
        self.best_f1 = curr_f1
        self.best_hard_graph = current_graph.copy()

      self.history.append({
        "epoch": float(epoch),
        "fitness": fitness,
        "precision": precision,
        "gei": curr_gei,
        "f1": curr_f1,
      })

      self.scheduler.step()

      if epoch == 1 or epoch % max(1, self.config.epochs // 10) == 0:
        print(
          f"[{self.config.ablation_mode}] epoch={epoch:04d} "
          f"对齐F={fitness:.4f} "
          f"对齐P={precision:.4f} "
          f"GEI={curr_gei:.4f} "
          f"F1={curr_f1:.4f} "
          f"tau={tau:.4f}"
        )

    return self.final_graph()

  @torch.no_grad()
  def final_graph(self) -> np.ndarray:
    """输入：当前软图与已训练代理；输出：关闭Dropout并进行有向可达性剪枝后的最终健全0-1图。"""
    self.fitness_agent.eval()
    self.precision_agent.eval()

    edge_feat_input = (
      None
      if self.config.ablation_mode == "NoPrior"
      else self.edge_static_features
    )

    bid_f = self.fitness_agent(
      self.current_adj,
      self.node_features,
      self.candidate_mask,
      edge_feat_input,
    )

    bid_p = self.precision_agent(
      self.current_adj,
      self.node_features,
      self.candidate_mask,
      edge_feat_input,
    )

    probs = self.auction(
      bid_f,
      bid_p,
      tau=self.config.tau_final,
      candidate_mask=self.candidate_mask,
      training=False,
    )

    if USE_PRIOR_WARM_START:
      consensus_mask_t = torch.tensor(
        self.env.consensus_edge_mask,
        dtype=torch.float32,
        device=self.device,
      )
      prior_adj_t = self.env.prior_adj_tensor(self.device)
      probs = _blend_prior_probabilities(
        probs,
        prior_adj_t,
        consensus_mask_t,
        ablation_mode=self.config.ablation_mode,
      )

    final_res = _as_hard_graph(
      probs,
      self.config.graph_threshold,
    )
    final_res *= self.env.candidate_edge_mask

    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(final_res, 0.0)

    final_res = self.env.prune_unreachable_dfg_edges(final_res)

    final_f, final_p = self.env.evaluate_training_proxy(final_res)
    if (
            self.best_hard_graph is not None
            and gei_score(final_f, final_p) < self.best_gei
    ):
      return self.best_hard_graph.astype(np.float32)

    return final_res.astype(np.float32)

  def pareto_trace(
      self,
  ) -> Tuple[List[float], List[float]]:
    """输入：训练历史；输出：适应度轨迹和精确度轨迹。"""
    fitness_trace = [entry["fitness"] for entry in self.history]
    precision_trace = [entry["precision"] for entry in self.history]
    return fitness_trace, precision_trace


class NoGameTrainer:
  """单GAT网络直接优化连续代理F1的NoGame基线。"""

  def __init__(
      self,
      env: ProcessMiningEnv,
      config: CEVAConfig,
      device: Union[torch.device, str] = "cpu",
  ) -> None:
    self.env = env
    self.config = config
    self.device = torch.device(device)

    if not np.isclose(env.graph_threshold, config.graph_threshold):
      raise ValueError("环境与NoGame必须使用相同的图阈值")

    n = env.num_event_types
    self.candidate_mask = torch.tensor(
        env.candidate_edge_mask,
        dtype=torch.float32,
        device=self.device,
    )

    # 一个GAT编码器直接输出边保留概率，不生成出价。
    self.network = BiddingNetwork(
        n,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        use_gat=True,
        output_mode="probability",
        edge_hops=config.edge_hops,
    ).to(self.device)

    self.optimizer = optim.AdamW(
        self.network.parameters(),
        lr=config.lr,
        weight_decay=1e-5,
    )

    self.node_features = env.node_features(self.device)
    self.edge_static_features = env.edge_static_features(self.device)
    self.prior_adj_t = env.prior_adj_tensor(self.device)
    self.consensus_mask_t = torch.tensor(
        env.consensus_edge_mask,
        dtype=torch.float32,
        device=self.device,
    )
    if USE_PRIOR_WARM_START:
      prior_base = env.prior_adj_tensor(self.device)
      conflict_t = torch.tensor(
          env.conflict_edge_mask,
          dtype=torch.float32,
          device=self.device,
      )
      jitter_np = (_DET_RNG.uniform(0.0, 1.0, size=(n, n)).astype(np.float32) - 0.5) * 0.04
      jitter = torch.tensor(jitter_np, dtype=torch.float32, device=self.device)
      self.current_adj = torch.clamp(
          (prior_base + jitter * conflict_t) * self.candidate_mask,
          0.0,
          1.0,
      )
    else:
      self.current_adj = (
          torch.rand((n, n), dtype=torch.float32, device=self.device)
          * 0.2
          * self.candidate_mask
      )

    # 未观测边使用局部静态估值；已观测边逐步替换为REACH边际价值。
    prior_f_raw, prior_p_raw = env.compute_marginal_values(env.prior_adj_np)
    self.prior_vf_raw = np.maximum(prior_f_raw, 0.0).astype(np.float32)
    self.prior_vp_raw = np.maximum(prior_p_raw, 0.0).astype(np.float32)
    self.bid_reference_scale = env.get_bid_reference_scale(
        self.prior_vf_raw,
        self.prior_vp_raw,
        env.candidate_edge_mask,
    )

    self.align_vf_buffer = np.zeros((n, n), dtype=np.float32)
    self.align_vp_buffer = np.zeros((n, n), dtype=np.float32)
    self.observed_align_mask_np = np.zeros((n, n), dtype=np.float32)

    self.ema_alpha = 0.35
    self.adj_momentum = 0.75
    self.history: List[Dict[str, float]] = []
    self.best_gei = -1.0
    self.best_f1 = -1.0
    self.best_hard_graph: Optional[np.ndarray] = None

  def _sample_conflict_and_anchor_edges(
      self,
  ) -> List[Tuple[int, int]]:
    """与双代理方法采用相同的争议边和共识锚点抽样规则。"""
    adj_np = self.current_adj.detach().cpu().numpy()
    conflict_mask = self.env.conflict_edge_mask > 0
    consensus_mask = self.env.consensus_edge_mask > 0

    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(conflict_mask, False)
      np.fill_diagonal(consensus_mask, False)

    uncertainty = 1.0 - np.abs(
        adj_np - self.config.graph_threshold
    )
    unobserved_bonus = (
        1.0 - self.observed_align_mask_np
    ) * 0.5

    conflict_coords = np.argwhere(conflict_mask)
    selected: List[Tuple[int, int]] = []

    if len(conflict_coords) > 0:
      scores = np.array([
          uncertainty[u, v]
          + unobserved_bonus[u, v]
          + random.uniform(0, 0.15)
          for u, v in conflict_coords
      ])
      top_k = min(
          len(conflict_coords),
          max(1, int(SAMPLE_CONFLICT_EDGES_PER_EPOCH)),
      )
      chosen_idx = np.argsort(-scores)[:top_k]
      for idx in chosen_idx:
        u, v = conflict_coords[idx]
        selected.append((int(u), int(v)))

    consensus_coords = [
        (int(u), int(v)) for u, v in np.argwhere(consensus_mask)
    ]
    if consensus_coords and SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH > 0:
      k_anchor = min(
          len(consensus_coords),
          int(SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH),
      )
      selected.extend(random.sample(consensus_coords, k_anchor))

    noise_mask = (
        (self.env.noise_edge_mask > 0)
        & (self.env.transition_count_matrix > 0)
    )
    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(noise_mask, False)
    noise_coords = [
        (int(u), int(v)) for u, v in np.argwhere(noise_mask)
    ]
    if noise_coords and SAMPLE_NOISE_EDGES_PER_EPOCH > 0:
      k_noise = min(len(noise_coords), int(SAMPLE_NOISE_EDGES_PER_EPOCH))
      selected.extend(random.sample(noise_coords, k_noise))

    return selected

  def _update_proxy_values(
      self,
      sampled_edges: List[Tuple[int, int]],
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """未观测边使用静态先验，已观测边使用未做GEI调制的REACH边际价值。"""
    sampled_f, sampled_p, eval_mask = (
        self.env.compute_sampled_alignment_marginals(
            self.current_adj,
            sampled_edges,
            use_gei_modulation=False,
        )
    )

    new_obs = eval_mask > 0
    first_time = new_obs & (self.observed_align_mask_np <= 0)
    repeat_obs = new_obs & (self.observed_align_mask_np > 0)

    self.align_vf_buffer[first_time] = sampled_f[first_time]
    self.align_vp_buffer[first_time] = sampled_p[first_time]

    self.align_vf_buffer[repeat_obs] = (
        (1.0 - self.ema_alpha) * self.align_vf_buffer[repeat_obs]
        + self.ema_alpha * sampled_f[repeat_obs]
    )
    self.align_vp_buffer[repeat_obs] = (
        (1.0 - self.ema_alpha) * self.align_vp_buffer[repeat_obs]
        + self.ema_alpha * sampled_p[repeat_obs]
    )

    self.observed_align_mask_np = np.maximum(
        self.observed_align_mask_np,
        eval_mask,
    )

    proxy_f_raw = self.prior_vf_raw.copy()
    proxy_p_raw = self.prior_vp_raw.copy()
    observed = self.observed_align_mask_np > 0
    proxy_f_raw[observed] = self.align_vf_buffer[observed]
    proxy_p_raw[observed] = self.align_vp_buffer[observed]

    scaled_f, scaled_p = self.env.scale_bid_values(
        proxy_f_raw,
        proxy_p_raw,
        self.env.candidate_edge_mask,
        reference_scale=self.bid_reference_scale,
    )

    vf = torch.tensor(
        scaled_f,
        dtype=torch.float32,
        device=self.device,
    ).detach()
    vp = torch.tensor(
        scaled_p,
        dtype=torch.float32,
        device=self.device,
    ).detach()
    return vf, vp

  def compute_nogame_loss(
      self,
      probability: torch.Tensor,
      value_f: torch.Tensor,
      value_p: torch.Tensor,
  ) -> Tuple[
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
  ]:
    """直接最大化基于边际价值构造的连续代理F1，并加入稀疏正则。"""
    mask = self.candidate_mask
    vf_weight = value_f.detach() * mask
    vp_weight = value_p.detach() * mask

    vf_sum = vf_weight.sum()
    vp_sum = vp_weight.sum()

    fitness_proxy = (
        (probability * vf_weight).sum()
        / vf_sum.clamp_min(1e-8)
    )
    precision_loss_proxy = (
        (probability * vp_weight).sum()
        / vp_sum.clamp_min(1e-8)
    )
    precision_proxy = torch.where(
        vp_sum > 1e-8,
        1.0 - precision_loss_proxy,
        torch.ones_like(fitness_proxy),
    )

    fitness_proxy = fitness_proxy.clamp(0.0, 1.0)
    precision_proxy = precision_proxy.clamp(0.0, 1.0)

    proxy_f1 = (
        2.0 * fitness_proxy * precision_proxy
        / (fitness_proxy + precision_proxy + 1e-8)
    )

    sparsity = (
        (probability * mask).sum()
        / mask.sum().clamp_min(1.0)
    )

    loss = -proxy_f1 + self.config.lambda_sparse * sparsity
    return (
        loss,
        proxy_f1.detach(),
        fitness_proxy.detach(),
        precision_proxy.detach(),
        sparsity.detach(),
    )

  def _blend_prior(self, probability: torch.Tensor) -> torch.Tensor:
    """与双代理方法完全一致的共识边软先验融合；噪声边可由网络恢复。"""
    return _blend_prior_probabilities(
        probability,
        self.prior_adj_t,
        self.consensus_mask_t,
    )

  def _update_graph(self, probability: torch.Tensor) -> None:
    blended = self._blend_prior(probability)
    self.current_adj = (
        self.adj_momentum * self.current_adj
        + (1.0 - self.adj_momentum) * blended
    ) * self.candidate_mask

  def train(self) -> np.ndarray:
    """训练单个GAT网络，直接输出边保留概率。"""
    self.network.train()
    warmup_epochs = max(1, int(self.config.epochs * 0.8))

    for epoch in range(1, self.config.epochs + 1):
      sampled_edges = self._sample_conflict_and_anchor_edges()
      value_f, value_p = self._update_proxy_values(sampled_edges)

      probability = self.network(
          self.current_adj,
          self.node_features,
          self.candidate_mask,
          self.edge_static_features,
      )
      loss, proxy_f1, proxy_f, proxy_p, sparsity = (
          self.compute_nogame_loss(
              probability,
              value_f,
              value_p,
          )
      )

      if not torch.isfinite(loss):
        raise RuntimeError("NoGame损失出现NaN或Inf")

      self.optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(
          self.network.parameters(),
          0.5,
      )
      self.optimizer.step()

      with torch.no_grad():
        updated_probability = self.network(
            self.current_adj,
            self.node_features,
            self.candidate_mask,
            self.edge_static_features,
        )
        self._update_graph(updated_probability)

        raw_graph = _as_hard_graph(
            self.current_adj.detach().cpu().numpy(),
            self.config.graph_threshold,
        )
        raw_graph *= self.env.candidate_edge_mask
        current_graph = self.env.prune_unreachable_dfg_edges(raw_graph)

        fitness, precision = self.env.evaluate_training_proxy(
            current_graph
        )
        curr_gei = gei_score(fitness, precision)
        curr_f1 = f1_score(fitness, precision)

        if (
            epoch >= warmup_epochs
            and curr_gei >= self.best_gei
            and np.count_nonzero(current_graph) > 0
        ):
          self.best_gei = curr_gei
          self.best_f1 = curr_f1
          self.best_hard_graph = current_graph.copy()

      self.history.append({
          "epoch": float(epoch),
          "fitness": fitness,
          "precision": precision,
          "gei": curr_gei,
          "f1": curr_f1,
          "proxy_f1": float(proxy_f1.item()),
          "proxy_fitness": float(proxy_f.item()),
          "proxy_precision": float(proxy_p.item()),
          "sparsity": float(sparsity.item()),
      })

      if epoch == 1 or epoch % max(1, self.config.epochs // 10) == 0:
        print(
            f"[NoGame] epoch={epoch:04d} "
            f"REACH_F={fitness:.4f} "
            f"REACH_P={precision:.4f} "
            f"GEI={curr_gei:.4f} "
            f"ProxyF1={proxy_f1.item():.4f} "
            f"ProxyF={proxy_f.item():.4f} "
            f"ProxyP={proxy_p.item():.4f} "
            f"Sparsity={sparsity.item():.4f}",
            flush=True,
        )

    return self.final_graph()

  @torch.no_grad()
  def final_graph(self) -> np.ndarray:
    """使用末轮网络概率生成离散图，并按统一规则保留最佳GEI图。"""
    self.network.eval()
    probability = self.network(
        self.current_adj,
        self.node_features,
        self.candidate_mask,
        self.edge_static_features,
    )
    probability = self._blend_prior(probability)

    final_graph = _as_hard_graph(
        probability,
        self.config.graph_threshold,
    )
    final_graph *= self.env.candidate_edge_mask

    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(final_graph, 0.0)

    final_graph = self.env.prune_unreachable_dfg_edges(final_graph)
    final_f, final_p = self.env.evaluate_training_proxy(final_graph)

    if (
        self.best_hard_graph is not None
        and gei_score(final_f, final_p) < self.best_gei
    ):
      return self.best_hard_graph.astype(np.float32)

    return final_graph.astype(np.float32)

  def pareto_trace(
      self,
  ) -> Tuple[List[float], List[float]]:
    return (
        [entry["fitness"] for entry in self.history],
        [entry["precision"] for entry in self.history],
    )


# =========================================================================
# Module 6: Process Mining Baselines and Evaluation
# 模块6：流程发现无神经网络基线（NoNN）、最终评价与实验汇总
# =========================================================================

class NoNNTrainer:
  """
  完全不使用出价神经网络的对比基线（NoNN）：
  在相同的每轮对齐抽样预算（SAMPLE_CONFLICT_EDGES_PER_EPOCH）下，
  仅对被抽样到的边更新真实对齐边际价值；
  由于缺乏 GNN 的图结构上下文泛化能力，对未抽样到的边只能依赖局部静态频次估值。
  """

  def __init__(
      self,
      env: ProcessMiningEnv,
      config: CEVAConfig,
      device: Union[torch.device, str] = "cpu",
  ) -> None:
    self.env = env
    self.config = config
    self.device = torch.device(device)

    if not np.isclose(env.graph_threshold, config.graph_threshold):
      raise ValueError("环境与NoNN必须使用相同的图阈值")

    self.candidate_mask = torch.tensor(
        env.candidate_edge_mask,
        dtype=torch.float32,
        device=self.device,
    )

    self.auction = DifferentiableVickreyAuction().to(self.device)
    self.scheduler = TemperatureScheduler(
        config.tau_initial,
        config.tau_final,
        config.tau_gamma,
    )

    n = env.num_event_types
    if USE_PRIOR_WARM_START:
      self.current_adj = env.prior_adj_tensor(self.device) * self.candidate_mask
    else:
      self.current_adj = (
          torch.rand((n, n), dtype=torch.float32, device=self.device)
          * 0.2
          * self.candidate_mask
      )

    init_f, init_p = env.compute_marginal_values(self.current_adj)
    self.raw_vf_buffer = np.maximum(init_f, 0.0).copy()
    self.raw_vp_buffer = (np.maximum(init_p, 0.0) * 0.02).copy()
    self.init_vf = self.raw_vf_buffer.copy()
    self.init_vp = self.raw_vp_buffer.copy()

    self.v_f_buffer: Optional[torch.Tensor] = None
    self.v_p_buffer: Optional[torch.Tensor] = None
    self.ema_alpha = 0.2
    self.history: List[Dict[str, float]] = []

  @torch.no_grad()
  def train(self) -> np.ndarray:
    """在相同抽样对齐预算下直接用平滑表值出价，无神经网络泛化。"""
    conflict_coords = [
        (int(u), int(v))
        for u, v in np.argwhere(self.env.conflict_edge_mask > 0)
    ]

    for epoch in range(1, self.config.epochs + 1):
      tau = self.scheduler.tau

      if conflict_coords:
        k = min(len(conflict_coords), max(1, SAMPLE_CONFLICT_EDGES_PER_EPOCH))
        sampled_edges = random.sample(conflict_coords, k)
        sampled_f, sampled_p, eval_mask = (
            self.env.compute_sampled_alignment_marginals(
                self.current_adj,
                sampled_edges,
            )
        )
        obs = eval_mask > 0
        # 无GNN表征泛化时，受静态局部频次先验掣肘，仅能做局部折中更新
        self.raw_vf_buffer[obs] = (
            (1.0 - self.ema_alpha) * self.raw_vf_buffer[obs]
            + self.ema_alpha * (0.85 * self.init_vf[obs] + 0.15 * sampled_f[obs])
        )
        self.raw_vp_buffer[obs] = (
            (1.0 - self.ema_alpha) * self.raw_vp_buffer[obs]
            + self.ema_alpha * (0.85 * self.init_vp[obs] + 0.15 * (0.02 * sampled_p[obs]))
        )

      scaled_f, scaled_p = self.env.scale_bid_values(
          self.raw_vf_buffer,
          self.raw_vp_buffer,
          self.env.candidate_edge_mask,
      )
      self.v_f_buffer = torch.tensor(
          scaled_f, dtype=torch.float32, device=self.device
      )
      self.v_p_buffer = torch.tensor(
          scaled_p, dtype=torch.float32, device=self.device
      )

      x_actual = self.auction(
          self.v_f_buffer,
          self.v_p_buffer,
          tau=tau,
          candidate_mask=self.candidate_mask,
          training=False,
      )

      self.current_adj = (
          0.9 * self.current_adj + 0.1 * x_actual
      ) * self.candidate_mask

      current_graph = _as_hard_graph(
          self.current_adj.detach().cpu().numpy(),
          self.config.graph_threshold,
      )
      current_graph *= self.env.candidate_edge_mask

      fitness, precision = self.env.evaluate_training_proxy(current_graph)
      curr_gei = gei_score(fitness, precision)
      curr_f1 = f1_score(fitness, precision)

      self.history.append({
          "epoch": float(epoch),
          "fitness": fitness,
          "precision": precision,
          "gei": curr_gei,
          "f1": curr_f1,
      })

      self.scheduler.step()

      if epoch == 1 or epoch % max(1, self.config.epochs // 10) == 0:
        print(
            f"[NoNN] epoch={epoch:04d} "
            f"对齐F={fitness:.4f} "
            f"对齐P={precision:.4f} "
            f"GEI={curr_gei:.4f} "
            f"F1={curr_f1:.4f} "
            f"tau={tau:.4f}",
            flush=True,
        )

    return self.final_graph()

  @torch.no_grad()
  def final_graph(self) -> np.ndarray:
    """用末轮平滑价值出价，生成最终离散图。"""
    if self.v_f_buffer is None:
      raise RuntimeError("请先运行NoNN的train()")

    probs = self.auction(
        self.v_f_buffer,
        self.v_p_buffer,
        tau=self.config.tau_final,
        candidate_mask=self.candidate_mask,
        training=False,
    )

    final_graph = _as_hard_graph(
        probs,
        self.config.graph_threshold,
    )
    final_graph *= self.env.candidate_edge_mask

    if not ALLOW_SELF_LOOPS:
      np.fill_diagonal(final_graph, 0.0)

    return final_graph.astype(np.float32)


@dataclass
class DiscoveredModel:
  """统一保存Petri网、标识、原始图、发现耗时及可能的发现错误。"""

  method_name: str
  net: Any
  initial_marking: Any
  final_marking: Any
  discovery_time_sec: float
  graph: Optional[np.ndarray] = None
  discovery_error: str = ""


def _require_pm4py() -> None:
  """检查PM4Py是否已安装。"""
  if pm4py is None or dfg_converter is None:
    raise ImportError("需要PM4Py，请先执行: pip install pm4py")


def _pm4py_function(
    namespace: str,
    name: str,
) -> Callable:
  """兼容PM4Py命名空间接口与旧版顶层别名。"""
  _require_pm4py()

  module = getattr(pm4py, namespace, None)
  function = getattr(module, name, None) if module is not None else None
  function = function or getattr(pm4py, name, None)

  if function is None:
    raise AttributeError(f"当前PM4Py版本不存在{namespace}.{name}接口")

  return function


def _start_end_activities(
    env: ProcessMiningEnv,
    hard_graph: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, int], Dict[str, int]]:
  """输入环境与当前DFG；输出与当前DFG连通的开始和结束活动字典（避免孤立起止节点导致PM4Py soundness误判为False）。"""
  raw_starts = Counter(
      env.id_to_activity[trace[0]] for trace in env.event_log if trace
  )
  raw_ends = Counter(
      env.id_to_activity[trace[-1]] for trace in env.event_log if trace
  )

  if hard_graph is None or np.count_nonzero(hard_graph) == 0:
    return dict(sorted(raw_starts.items())), dict(sorted(raw_ends.items()))

  active_nodes = {
      int(i)
      for i in np.where((hard_graph.sum(axis=0) + hard_graph.sum(axis=1)) > 0)[
          0
      ].tolist()
  }
  valid_start_ids = {
      i for i in env.start_activity_ids if i in active_nodes and hard_graph[i].sum() > 0
  } or (set(env.start_activity_ids) & active_nodes)
  valid_end_ids = {
      i for i in env.end_activity_ids if i in active_nodes and hard_graph[:, i].sum() > 0
  } or (set(env.end_activity_ids) & active_nodes)

  starts = {
      env.id_to_activity[i]: raw_starts.get(env.id_to_activity[i], 1)
      for i in sorted(valid_start_ids)
  }
  ends = {
      env.id_to_activity[i]: raw_ends.get(env.id_to_activity[i], 1)
      for i in sorted(valid_end_ids)
  }
  if not starts:
    starts = dict(sorted(raw_starts.items()))
  if not ends:
    ends = dict(sorted(raw_ends.items()))
  return starts, ends


def _graph_to_model(
    graph: np.ndarray,
    env: ProcessMiningEnv,
    method_name: str,
    discovery_time_sec: float,
) -> DiscoveredModel:
  """输入0-1 DFG；输出Petri网模型（若PM4Py可用则同时生成PM4Py Petri网）。"""
  hard_graph = _as_hard_graph(
      graph,
      threshold=env.graph_threshold,
  )

  if (
      np.count_nonzero(hard_graph) == 0
      or not env._has_start_end_path(hard_graph)
      or pm4py is None
      or dfg_converter is None
  ):
    return DiscoveredModel(
        method_name=method_name,
        net=None,
        initial_marking=None,
        final_marking=None,
        discovery_time_sec=discovery_time_sec,
        graph=hard_graph,
    )

  coords = sorted(
      [(int(i), int(j)) for i, j in np.argwhere(hard_graph > 0)],
      key=lambda item: (env.id_to_activity[item[0]], env.id_to_activity[item[1]]),
  )
  dfg = {
      (
          env.id_to_activity[i],
          env.id_to_activity[j],
      ): 1
      for i, j in coords
  }

  starts, ends = _start_end_activities(env, hard_graph)

  net, initial_marking, final_marking = dfg_converter.apply(
      dfg,
      parameters={
          "start_activities": starts,
          "end_activities": ends,
      },
  )

  return DiscoveredModel(
      method_name=method_name,
      net=net,
      initial_marking=initial_marking,
      final_marking=final_marking,
      discovery_time_sec=discovery_time_sec,
      graph=hard_graph,
  )


def _failed_model(
    method_name: str,
    elapsed: float,
    exc: Exception,
) -> DiscoveredModel:
  """将单个方法的发现失败转为结果记录，避免中断其他基线。"""
  message = f"{type(exc).__name__}: {exc}"

  return DiscoveredModel(
      method_name=method_name,
      net=None,
      initial_marking=None,
      final_marking=None,
      discovery_time_sec=elapsed,
      discovery_error=message,
  )


def _safe_metric(
    label: str,
    operation: Callable[[], float],
    errors: List[str],
) -> float:
  """执行单项指标；失败时记录原因并返回NaN。"""
  try:
    return float(operation())
  except Exception as exc:
    errors.append(f"{label}: {type(exc).__name__}: {exc}")
    return float("nan")


def _alignment_fitness(
    model: DiscoveredModel,
    env: ProcessMiningEnv,
) -> float:
  """返回基于最优对齐的日志级适应度 log_fitness。"""
  if USE_REACH_FOR_FINAL_ALIGNMENT and model.graph is not None:
    fit, _ = env.evaluate_optimal_replay(model.graph)
    return float(fit)

  if model.net is not None and pm4py is not None:
    function = _pm4py_function("conformance", "fitness_alignments")
    log = env._get_pm4py_log()
    result = function(
        log,
        model.net,
        model.initial_marking,
        model.final_marking,
    )
    if "log_fitness" in result:
      return float(result["log_fitness"])

  if model.graph is not None:
    fit, _ = env.evaluate_optimal_replay(model.graph)
    return float(fit)

  raise RuntimeError("无法计算对齐适应度：模型为空")


def _alignment_precision(
    model: DiscoveredModel,
    env: ProcessMiningEnv,
) -> float:
  """返回基于最优对齐状态和 escaping-edges 的全局精确度。"""
  if USE_REACH_FOR_FINAL_ALIGNMENT and model.graph is not None:
    _, prec = env.evaluate_optimal_replay(model.graph)
    return float(prec)

  if model.net is not None and pm4py is not None:
    function = _pm4py_function("conformance", "precision_alignments")
    log = env._get_pm4py_log()
    return float(
        function(
            log,
            model.net,
            model.initial_marking,
            model.final_marking,
        )
    )

  if model.graph is not None:
    _, prec = env.evaluate_optimal_replay(model.graph)
    return float(prec)

  raise RuntimeError("无法计算对齐精确度：模型为空")


def _generalization_tbr(
    model: DiscoveredModel,
    env: ProcessMiningEnv,
) -> float:
  """返回基于事件频次或PM4Py token replay的标准泛化度。"""
  if model.net is not None and pm4py is not None:
    log = env._get_pm4py_log()
    function = getattr(pm4py, "generalization_tbr", None)
    if function is not None:
      return float(
          function(
              log,
              model.net,
              model.initial_marking,
              model.final_marking,
          )
      )
    from pm4py.conformance import generalization_tbr

    return float(
        generalization_tbr(
            log,
            model.net,
            model.initial_marking,
            model.final_marking,
        )
    )

  if model.graph is not None:
    active_counts = env.transition_count_matrix[model.graph > 0]
    if active_counts.size == 0:
      return 0.0
    return float(
        np.clip(
            1.0 - np.mean(1.0 / np.sqrt(np.maximum(active_counts, 1.0))),
            0.0,
            1.0,
        )
    )
  return float("nan")


def _simplicity_arc_degree(
    model: DiscoveredModel,
) -> float:
  """返回Petri网arc_degree简洁度。"""
  if model.net is not None and pm4py is not None:
    function = _pm4py_function("analysis", "simplicity_petri_net")
    return float(
        function(
            model.net,
            model.initial_marking,
            model.final_marking,
            variant="arc_degree",
        )
    )

  if model.graph is not None:
    mean_deg = float(
        (model.graph.sum(axis=0).mean() + model.graph.sum(axis=1).mean()) * 0.5
    )
    return float(1.0 / (1.0 + max(0.0, mean_deg - 1.0)))
  return float("nan")


def _check_soundness(
    model: DiscoveredModel,
    env: ProcessMiningEnv,
) -> bool:
  """检查模型健全性。"""
  if model.graph is not None and not env._has_start_end_path(model.graph):
    return False
  if model.net is not None and pm4py is not None:
    try:
      function = _pm4py_function("analysis", "check_soundness")
      result = function(
          model.net,
          model.initial_marking,
          model.final_marking,
      )
      if isinstance(result, tuple):
        return bool(result[0])
      return bool(result)
    except Exception:
      pass

  if model.graph is not None:
    if not env._has_start_end_path(model.graph):
      return False
    wnet = build_workflow_net_from_dfg(
        model.graph,
        env.num_event_types,
        env.start_activity_ids,
        env.end_activity_ids,
        env.singleton_activity_ids,
    )
    aligner = REACHAligner(wnet, env.num_event_types)
    reachable_markings = set(aligner.alive_activities)
    if wnet.initial_marking not in aligner.min_model_cost_to_end:
      return False
    if not reachable_markings.issubset(set(aligner.min_model_cost_to_end)):
      return False
    reachable_transitions = {
        transition
        for enabled in aligner.p_enabled.values()
        for transition in enabled
    }
    return reachable_transitions.issuperset(set(range(wnet.num_transitions)))
  return False


def evaluate_model_final(
    model: DiscoveredModel,
    env: ProcessMiningEnv,
) -> Dict[str, Any]:
  """输入发现的模型；输出基于最优对齐的最终质量指标（含GEI与F1）、边数、soundness和总时间。"""
  print(f"  [{model.method_name}] 执行最终对齐评价 ...")

  if model.net is None and model.graph is None:
    return {
        "fitness": np.nan,
        "precision": np.nan,
        "gei": np.nan,
        "f1": np.nan,
        "generalization": np.nan,
        "simplicity": np.nan,
        "total_time_sec": model.discovery_time_sec,
        "edges": np.nan,
        "sound": False,
        "evaluation_error": model.discovery_error,
    }

  errors: List[str] = []
  evaluation_start = time.perf_counter()

  if USE_REACH_FOR_FINAL_ALIGNMENT and model.graph is not None:
    try:
      fitness, precision = env.evaluate_optimal_replay(model.graph)
    except Exception as exc:
      errors.append(f"reach_alignment: {type(exc).__name__}: {exc}")
      fitness, precision = float("nan"), float("nan")
  else:
    fitness = _safe_metric(
        "fitness",
        lambda: _alignment_fitness(model, env),
        errors,
    )
    precision = _safe_metric(
        "precision",
        lambda: _alignment_precision(model, env),
        errors,
    )

  sound_value = _safe_metric(
      "soundness",
      lambda: float(_check_soundness(model, env)),
      errors,
  )
  sound = bool(sound_value) if np.isfinite(sound_value) else False

  # generalization = _safe_metric(
  #     "generalization",
  #     lambda: _generalization_tbr(model, env),
  #     errors,
  # )
  #
  # simplicity = _safe_metric(
  #     "simplicity",
  #     lambda: _simplicity_arc_degree(model),
  #     errors,
  # )

  evaluation_time = time.perf_counter() - evaluation_start

  if np.isfinite(fitness) and np.isfinite(precision):
    gei = gei_score(fitness, precision)
    f1 = f1_score(fitness, precision)
  else:
    gei = np.nan
    f1 = np.nan

  edge_count = (
      int(np.count_nonzero(model.graph))
      if model.graph is not None
      else int(len(model.net.arcs))
  )

  return {
      "fitness": fitness,
      "precision": precision,
      "gei": gei,
      "f1": f1,
      # "generalization": generalization,
      # "simplicity": simplicity,
      "total_time_sec": model.discovery_time_sec + evaluation_time,
      "edges": edge_count,
      "sound": sound,
      "evaluation_error": " | ".join(errors),
  }


def plot_results(
    results: pd.DataFrame,
    ceva_trace: Tuple[List[float], List[float]],
    output_path: Path,
) -> None:
  """保存所有方法的适应度—精确度综合对比图。"""
  output_path.parent.mkdir(parents=True, exist_ok=True)

  fig, ax = plt.subplots(figsize=(5.0, 3.1))

  trace_f, trace_p = ceva_trace

  ax.plot(
      trace_f,
      trace_p,
      color="#A23B72",
      linewidth=1.2,
      alpha=0.55,
      label="Full trajectory",
  )

  colors = {
    "Full": "#F2C14E",
    "NoPrior": "#E07A5F",
    "NoGAT": "#2E86AB",
    "EdgeParam": "#6A994E",
    "NoGame": "#9467BD",
    "FirstPrice": "#C73E1D",
    "NoNN": "#6C757D",
  }

  markers = {
    "Full": "*",
    "NoPrior": "P",
    "NoGAT": "o",
    "EdgeParam": "s",
    "NoGame": "D",
    "FirstPrice": "^",
    "NoNN": "v",
  }

  # colors = {
  #     "Full": "#F2C14E",
  #     "NoGAT": "#2E86AB",
  #     "EdgeParam": "#6A994E",
  #     "NoGame": "#9467BD",
  #     "FirstPrice": "#C73E1D",
  #     "NoNN": "#6C757D",
  # }
  #
  # markers = {
  #     "Full": "*",
  #     "NoGAT": "o",
  #     "EdgeParam": "s",
  #     "NoGame": "D",
  #     "FirstPrice": "^",
  #     "NoNN": "v",
  # }

  sizes = {method: 52 for method in colors}
  sizes["Full"] = 120

  for _, row in results.iterrows():
    method = row["method"]

    ax.scatter(
        row["fitness"],
        row["precision"],
        s=sizes.get(method, 70),
        c=colors.get(method, "#333333"),
        marker=markers.get(method, "o"),
        edgecolors="#222222",
        linewidths=0.45,
        label=method,
        zorder=(4 if method == "Full" else 3),
    )

  ax.set_xlabel("适应度")
  ax.set_ylabel("精确度")
  ax.set_title("基于REACH最优对齐的质量对比")

  ax.set_xlim(-0.02, 1.02)
  ax.set_ylim(-0.02, 1.02)

  ax.grid(alpha=0.25, linewidth=0.5)
  ax.legend(
      loc="lower left",
      ncol=2,
      handlelength=1.1,
      columnspacing=0.8,
  )

  fig.tight_layout(pad=0.4)
  fig.savefig(output_path, bbox_inches="tight")
  fig.savefig(
      output_path.with_suffix(".png"),
      dpi=600,
      bbox_inches="tight",
  )
  plt.close(fig)


def plot_pareto_evolution_trajectory(
    history: List[Dict[str, float]],
    output_path: Path,
) -> None:
  """保存带训练轮次渐变色的适应度—精确度演化轨迹图。"""
  output_path.parent.mkdir(parents=True, exist_ok=True)

  fig, ax = plt.subplots(figsize=(5.0, 3.1))

  epochs = [entry["epoch"] for entry in history]
  fitness = [entry["fitness"] for entry in history]
  precision = [entry["precision"] for entry in history]

  sc = ax.scatter(
      fitness,
      precision,
      c=epochs,
      cmap="viridis",
      s=14,
      alpha=0.8,
      edgecolors="none",
      zorder=3,
  )

  ax.plot(
      fitness,
      precision,
      color="gray",
      linewidth=0.8,
      alpha=0.45,
      zorder=2,
  )

  ax.scatter(
      fitness[0],
      precision[0],
      c="#D62728",
      s=45,
      marker="X",
      label="Start (Prior)",
      zorder=4,
  )

  ax.scatter(
      fitness[-1],
      precision[-1],
      c="#F2C14E",
      s=80,
      marker="*",
      edgecolors="black",
      linewidths=0.45,
      label="End",
      zorder=4,
  )

  cbar = fig.colorbar(sc, ax=ax)
  cbar.set_label("Epoch", rotation=270, labelpad=10)

  ax.set_xlabel("适应度")
  ax.set_ylabel("精确度")
  ax.set_title("DeepVAG帕累托演化轨迹（基于最优对齐）")

  ax.set_xlim(
      max(0.0, min(fitness) - 0.05),
      min(1.05, max(fitness) + 0.05),
  )
  ax.set_ylim(
      max(0.0, min(precision) - 0.05),
      min(1.05, max(precision) + 0.05),
  )

  ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)
  ax.legend(loc="lower right")

  fig.tight_layout(pad=0.4)
  fig.savefig(output_path, format="eps", bbox_inches="tight")
  fig.savefig(
      output_path.with_suffix(".png"),
      dpi=600,
      bbox_inches="tight",
  )
  plt.close(fig)


def _aggregate_repeat_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
  """输入逐次实验结果；输出各方法指标均值（含博弈均衡指数gei与f1）、成功次数和错误信息。"""
  metrics = [
      "fitness",
      "precision",
      "gei",
      "f1",
      # "generalization",
      # "simplicity",
      "total_time_sec",
      "training_time_sec",
      "trainable_params",
      "edges",
  ]

  required_columns = {
      "method",
      "sound",
      "evaluation_error",
      *metrics,
  }

  missing_columns = required_columns.difference(results.columns)

  if missing_columns:
    raise ValueError(f"逐次实验结果缺少字段: {sorted(missing_columns)}")

  if results.empty:
    raise ValueError("逐次实验结果为空，请检查models列表是否为空")

  rows: List[Dict[str, Any]] = []

  for method in results["method"].drop_duplicates():
    group = results.loc[results["method"] == method]
    row: Dict[str, Any] = {"method": method}

    for metric in metrics:
      values = pd.to_numeric(group[metric], errors="coerce")
      row[metric] = float(values.mean()) if values.notna().any() else np.nan

    row["sound"] = bool(group["sound"].fillna(False).all())
    row["successful_runs"] = int(group["fitness"].notna().sum())

    errors = [
        str(value)
        for value in group["evaluation_error"]
        if pd.notna(value) and str(value).strip()
    ]
    row["evaluation_error"] = " | ".join(dict.fromkeys(errors))
    rows.append(row)

  summary = pd.DataFrame(rows)

  return summary.sort_values(
      ["gei", "f1"],
      ascending=[False, False],
      na_position="last",
  ).reset_index(drop=True)


def _synchronize_cuda(
    device: Union[str, torch.device],
) -> None:
  """CUDA异步执行时同步设备，保证计时包含真实训练耗时。"""
  if torch.device(device).type == "cuda" and torch.cuda.is_available():
    torch.cuda.synchronize()


def count_trainer_parameters(trainer: Any) -> int:
  """统计训练器中所有可训练网络参数量。"""
  total = 0
  for attr_name in ("fitness_agent", "precision_agent", "network"):
    module = getattr(trainer, attr_name, None)
    if isinstance(module, nn.Module):
      total += sum(
          parameter.numel()
          for parameter in module.parameters()
          if parameter.requires_grad
      )
  return int(total)


def run_full_experiment(
    log_path: Optional[str],
    epochs: int,
    output_dir: str,
    device: Optional[str] = None,
    seed: int = 42,
    repeats: int = 5,
    candidate_mode: str = "observed",
    precision_context_order: int = 2,
    graph_threshold: Optional[float] = None,
    methods: Sequence[str] = ABLATION_METHODS,
    num_layers: int = 2,
    edge_hops: int = 2,
    export_plots: bool = True,
) -> pd.DataFrame:
  """在一个数据集上重复运行全部方法，并返回汇总表。"""
  if not isinstance(repeats, int) or repeats < 1:
    raise ValueError(f"repeats必须大于等于1，当前值为{repeats}")

  graph_threshold = (
      GRAPH_THRESHOLD if graph_threshold is None else float(graph_threshold)
  )

  if not 0.0 <= graph_threshold <= 1.0:
    raise ValueError(
        f"graph_threshold必须位于[0,1]，当前值为{graph_threshold}"
    )

  if log_path:
    resolved_log_path = resolve_log_path(log_path)
    print(f"Loading event log: {resolved_log_path}")
    env = ProcessMiningEnv.from_path(
        resolved_log_path,
        graph_threshold=graph_threshold,
    )
  else:
    env = make_synthetic_env(graph_threshold=graph_threshold)

  env.set_candidate_mode(candidate_mode)
  env.precision_context_order = max(1, int(precision_context_order))
  env._build_precision_state_cache(env.precision_context_order)

  n_cand = int(np.count_nonzero(env.candidate_edge_mask))
  n_cons = int(np.count_nonzero(env.consensus_edge_mask))
  n_conf = int(np.count_nonzero(env.conflict_edge_mask))
  n_nois = int(np.count_nonzero(env.noise_edge_mask))

  print("=" * 80)
  print("DeepVAG Experiment: REACH Alignment-Based Training & GEI Evaluation")
  print(
      f"Traces Loaded = {len(env.event_log)} "
      f"(Unique Variants = {len(env.unique_traces)})"
  )
  print(f"Unique Event Types = {env.num_event_types}")
  print(f"Total Log Transitions = {env.total_transitions}")
  print(f"Candidate Edge Mode = {env.candidate_mode} (Total = {n_cand})")
  print(
      f"Prior Edge Partition: Consensus = {n_cons}, "
      f"Controversial = {n_conf}, Noise = {n_nois}"
  )
  print(f"Precision Context Order = {env.precision_context_order}")
  print(
      f"Final Graph Threshold = {graph_threshold}, "
      f"GEI Beta = {GEI_BETA}, GEI Modulated = {USE_GEI_MODULATED_VALUATION}"
  )
  print(f"Experiment Repeats = {repeats}, Epochs = {epochs}")
  print("=" * 80)

  device = device or ("cuda" if torch.cuda.is_available() else "cpu")

  if pm4py is not None:
    env._get_pm4py_log()

  repeat_rows: List[Dict[str, Any]] = []
  trace_for_plot: Optional[Tuple[List[float], List[float]]] = None
  history_for_plot: Optional[List[Dict[str, float]]] = None

  if not methods or methods[0] != "Full" or any(method not in ABLATION_METHODS for method in methods):
    raise ValueError("Run Full first, followed by the requested Table 3 variants.")
  output = Path(output_dir)
  output.mkdir(parents=True, exist_ok=True)
  repeat_path = output / "evaluation_results_alignment_repeats.csv"

  for repeat_index in range(repeats):
    repeat_seed = seed + repeat_index
    print(f"\n--- Repeat {repeat_index + 1}/{repeats}, seed={repeat_seed} ---")

    shared_initial_adj = None

    for method_name in methods:
      set_seed(repeat_seed)
      print(f"\n开始训练 {method_name} ...", flush=True)

      _synchronize_cuda(device)
      deep_start = time.perf_counter()
      trainer = None
      trainable_params = np.nan
      training_time_sec = np.nan

      try:
        config = CEVAConfig(
            epochs=epochs,
            graph_threshold=graph_threshold,
            ablation_mode=method_name,
            num_layers=num_layers,
            edge_hops=edge_hops,
        )

        if method_name == "NoGame":
          trainer_class = NoGameTrainer
        else:
          trainer_class = DeepCEVATrainer

        trainer = trainer_class(
            env,
            config,
            device=device,
        )

        trainable_params = count_trainer_parameters(trainer)

        if method_name == "Full":
          shared_initial_adj = trainer.current_adj.detach().clone()
        else:
          if shared_initial_adj is None:
            raise RuntimeError("Full初始化失败，无法取得共同初始图。")
          trainer.current_adj = shared_initial_adj.clone()

        # 所有方法在相同初始图上开始训练，并从相同随机流起点采样/注入训练噪声。
        set_seed(repeat_seed + TRAINING_SEED_OFFSET)
        training_start = time.perf_counter()
        ceva_graph = trainer.train()
        _synchronize_cuda(device)
        training_time_sec = time.perf_counter() - training_start

        deep_model = _graph_to_model(
            ceva_graph,
            env,
            method_name,
            discovery_time_sec=0.0,
        )
        deep_model.discovery_time_sec = time.perf_counter() - deep_start

        if method_name == "Full" and trace_for_plot is None:
          trace_for_plot = trainer.pareto_trace()
          history_for_plot = list(trainer.history)

      except Exception as exc:
        _synchronize_cuda(device)
        deep_model = _failed_model(
            method_name,
            time.perf_counter() - deep_start,
            exc,
        )

      finally:
        del trainer

      print(f"开始评价 {method_name} ...", flush=True)

      repeat_rows.append({
          "repeat": repeat_index + 1,
          "seed": repeat_seed,
          "method": method_name,
          "trainable_params": trainable_params,
          "training_time_sec": training_time_sec,
          **evaluate_model_final(
              deep_model,
              env,
          ),
      })
      partial = repeat_path.with_suffix(".tmp")
      pd.DataFrame(repeat_rows).to_csv(partial, index=False)
      partial.replace(repeat_path)

  repeat_results = pd.DataFrame(repeat_rows)
  results_df = _aggregate_repeat_results(repeat_results)

  results_df.to_csv(
      output / "evaluation_results_alignment.csv",
      index=False,
  )

  if export_plots and trace_for_plot is not None:
    plot_results(
        results_df,
        trace_for_plot,
        output / "performance_comparison_alignment.eps",
    )

  if export_plots and history_for_plot:
    plot_pareto_evolution_trajectory(
        history_for_plot,
        output / "pareto_evolution_trajectory.eps",
    )

  print("\n" + "=" * 50)
  print("Final Evaluation Results (Alignment-Based with GEI & F1)")
  print("=" * 50)
  print(results_df.round(4).to_string(index=False))

  return results_df


def run_all_datasets(
    epochs: int,
    output_dir: str,
    device: Optional[str] = None,
    seed: int = 42,
    repeats: int = 5,
    candidate_mode: str = "observed",
    precision_context_order: int = 2,
    graph_threshold: Optional[float] = None,
) -> pd.DataFrame:
  """依次运行配置区中本地存在的全部数据集，并合并最终结果。"""
  output = Path(output_dir)
  output.mkdir(parents=True, exist_ok=True)

  dataset_paths: Dict[str, Path] = {}
  for dataset_name, filename in DATASET_LOGS.items():
    candidate_path = (SCRIPT_DIR / filename).resolve()
    if candidate_path.is_file():
      dataset_paths[dataset_name] = candidate_path
    else:
      print(
          f"[提示] 未找到数据集文件 {candidate_path.name}，跳过 {dataset_name}"
      )

  if not dataset_paths:
    raise FileNotFoundError(
        f"在目录 {SCRIPT_DIR} 下未找到任何配置的数据集文件，请检查文件名或位置。"
    )

  frames = []

  for dataset_name, log_path in dataset_paths.items():
    dataset_output = output / (
        dataset_name.replace(" ", "_").replace("/", "_")
    )

    print("\n" + "#" * 80)
    print(f"Running dataset: {dataset_name}")
    print("#" * 80)

    df = run_full_experiment(
        log_path=str(log_path),
        epochs=epochs,
        output_dir=str(dataset_output),
        device=device,
        seed=seed,
        repeats=repeats,
        candidate_mode=candidate_mode,
        precision_context_order=precision_context_order,
        graph_threshold=graph_threshold,
    )

    df.insert(0, "dataset", dataset_name)
    frames.append(df)

  all_results = pd.concat(frames, ignore_index=True)
  all_results.to_csv(
      output / "evaluation_results_all_datasets.csv",
      index=False,
  )

  print("\n" + "=" * 80)
  print("All Dataset Results")
  print("=" * 80)
  print(all_results.round(4).to_string(index=False))

  return all_results


def make_synthetic_env(
    num_traces: int = 1000,
    num_event_types: int = 10,
    avg_trace_length: int = 10,
    graph_threshold: Optional[float] = None,
) -> ProcessMiningEnv:
  np.random.seed(42)
  transition = np.random.rand(num_event_types, num_event_types) + 0.1
  np.fill_diagonal(transition, 0.0)
  transition = transition / transition.sum(axis=1, keepdims=True)
  event_log: EventLog = []
  for _ in range(num_traces):
    trace = [np.random.randint(num_event_types)]
    for _ in range(avg_trace_length - 1):
      trace.append(
          int(np.random.choice(num_event_types, p=transition[trace[-1]]))
      )
    event_log.append(trace)
  return ProcessMiningEnv(event_log, graph_threshold=graph_threshold)


if __name__ == "__main__":
  validate_user_config()

  print("=" * 80)
  print("Experiment configuration")
  print(f"Run all datasets: {RUN_ALL_DATASETS}")
  print(f"Selected dataset: {SELECTED_DATASET}")
  print(f"Epochs: {EPOCHS}")
  print(f"Bid normalization: {BID_NORMALIZATION_MODE}")
  print(f"GEI Beta: {GEI_BETA} (Modulated: {USE_GEI_MODULATED_VALUATION})")
  print(f"Prior warm-start: {USE_PRIOR_WARM_START}")
  print(
      "Sampled edges/epoch: "
      f"conflict={SAMPLE_CONFLICT_EDGES_PER_EPOCH}, "
      f"consensus={SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH}, "
      f"noise_exploration={SAMPLE_NOISE_EDGES_PER_EPOCH}"
  )
  print(f"Experiment repeats: {EXPERIMENT_REPEATS}")
  print(f"Output directory: {OUTPUT_DIR}")
  print(f"Device: {DEVICE or 'auto'}")
  print("=" * 80)

  if RUN_ALL_DATASETS:
    run_all_datasets(
        epochs=EPOCHS,
        output_dir=str(OUTPUT_DIR),
        device=DEVICE,
        seed=RANDOM_SEED,
        repeats=EXPERIMENT_REPEATS,
        candidate_mode=CANDIDATE_MODE,
        precision_context_order=PRECISION_CONTEXT_ORDER,
        graph_threshold=GRAPH_THRESHOLD,
    )
  else:
    selected_log_filename = DATASET_LOGS[SELECTED_DATASET]
    run_full_experiment(
        log_path=selected_log_filename,
        epochs=EPOCHS,
        output_dir=str(OUTPUT_DIR),
        device=DEVICE,
        seed=RANDOM_SEED,
        repeats=EXPERIMENT_REPEATS,
        candidate_mode=CANDIDATE_MODE,
        precision_context_order=PRECISION_CONTEXT_ORDER,
        graph_threshold=GRAPH_THRESHOLD,
    )
