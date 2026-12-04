"""Game rules and tunable model / planner parameters.

Scoring defaults follow the 2026/27 FPL rules (goalkeeper goals = 10 pts,
defensive contributions still scored, two sets of chips with the first set
expiring at the GW19 deadline). Everything is a plain dataclass so it can be
overridden from the CLI or from Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GKP, DEF, MID, FWD = 1, 2, 3, 4
POSITIONS = {GKP: "GKP", DEF: "DEF", MID: "MID", FWD: "FWD"}

SQUAD_SIZE = 15
SQUAD_LIMITS = {GKP: 2, DEF: 5, MID: 5, FWD: 3}
LINEUP_SIZE = 11
LINEUP_MIN = {GKP: 1, DEF: 3, MID: 2, FWD: 1}
LINEUP_MAX = {GKP: 1, DEF: 5, MID: 5, FWD: 3}
MAX_PER_TEAM = 3
MAX_FREE_TRANSFERS = 5
HIT_COST = 4
LAST_GW = 38

CHIP_NAMES = {
    "wildcard": "Wildcard",
    "freehit": "Free Hit",
    "bboost": "Bench Boost",
    "3xc": "Triple Captain",
}

# Used only when the API's bootstrap does not publish chip windows.
DEFAULT_CHIP_WINDOWS = [
    ("wildcard", 2, 19), ("wildcard", 20, 38),
    ("freehit", 2, 19), ("freehit", 20, 38),
    ("bboost", 1, 19), ("bboost", 20, 38),
    ("3xc", 1, 19), ("3xc", 20, 38),
]


@dataclass
class Scoring:
    appearance_lt60: float = 1
    appearance_60: float = 2
    goal: dict = field(default_factory=lambda: {GKP: 10, DEF: 6, MID: 5, FWD: 4})
    assist: float = 3
    clean_sheet: dict = field(default_factory=lambda: {GKP: 4, DEF: 4, MID: 1, FWD: 0})
    goals_conceded_per_2: dict = field(default_factory=lambda: {GKP: -1, DEF: -1, MID: 0, FWD: 0})
    saves_per_3: float = 1
    defcon_points: float = 2
    # DEF: clearances+blocks+interceptions+tackles; MID/FWD also count recoveries.
    defcon_threshold: dict = field(default_factory=lambda: {GKP: None, DEF: 10, MID: 12, FWD: 12})
    yellow: float = -1
    red: float = -3


@dataclass
class ModelParams:
    # Bayesian shrinkage strength, expressed in "90-minute appearances" of prior.
    k_xg: float = 6.0
    k_xa: float = 6.0
    k_bonus: float = 8.0
    k_saves: float = 6.0
    k_defcon: float = 4.0
    k_cards: float = 10.0
    k_start: float = 3.0           # prior games for start probability
    min_minutes_for_prior_fit: int = 450
    # Team strength model
    team_ridge: float = 2.0         # L2 penalty on attack/defence log-ratings
    team_time_decay: float = 0.97   # per-gameweek weight decay for older fixtures
    team_xg_weight: float = 0.6     # blend of xG-based vs goals-based ratings
    # Minutes model
    history_decay: float = 0.8      # per-match decay when using player match history
    sub_minutes: float = 20.0
    dgw_rotation: float = 0.92      # start-prob multiplier for 2nd game in a double
    defcon_dispersion: float = 8.0  # negative-binomial r (lower = more variance)
    bonus_attack_share: float = 0.4 # share of bonus that scales with fixture attack


# horizon, per-week discount, value of a free transfer still banked at the end.
# ``None`` horizon means every remaining gameweek.
# Single looks at this gameweek only, which is also how a Free Hit squad is chosen.
# 2, 3 and 4 look a few weeks ahead, discounted a little less than the 6-week plan.
# Short is the default. Medium and long let later weeks count, with a milder discount
# so the extra weeks are not ignored.
_FEW = (0.95, 1.2)  # discount, value of a banked free transfer
PLAN_MODES = {
    "single": (1, 1.0, 0.0),
    "2": (2, *_FEW),
    "3": (3, *_FEW),
    "4": (4, *_FEW),
    "short": (6, 0.88, 1.5),
    "medium": (12, 0.94, 1.5),
    "long": (None, 0.97, 1.5),
}

MODE_LABELS = {
    "single": "this gameweek only",
    "2": "next 2 gameweeks",
    "3": "next 3 gameweeks",
    "4": "next 4 gameweeks",
    "short": "short term",
    "medium": "medium term",
    "long": "long term",
}


@dataclass
class PlannerParams:
    horizon: int = 6
    discount: float = 0.88          # weight multiplier per gameweek into the future
    bench_weight: dict = field(default_factory=lambda: {GKP: 0.02, DEF: 0.10, MID: 0.10, FWD: 0.10})
    ft_value: float = 1.5           # value of each free transfer banked at horizon end
    hit_cost: float = HIT_COST
    max_hits_per_gw: int = 2
    pool_top: dict = field(default_factory=lambda: {GKP: 10, DEF: 30, MID: 36, FWD: 22})
    pool_value: int = 6             # extra cheap/high value players per position
    time_limit: float = 60.0
    mip_gap: float = 0.005
    allow_chips: bool = True
    mode: str = "short"
    # Official rule: a Wildcard or Free Hit keeps the free transfers you already
    # had. It does not grant the usual +1. Set this to accrue on those weeks anyway.
    ft_accrue_on_chip: bool = False


def apply_plan_mode(pp: PlannerParams, mode: str, remaining: int) -> PlannerParams:
    """Set horizon, discount and banked-transfer value from a named mode."""
    horizon, discount, ft_value = PLAN_MODES[mode]
    pp.mode = mode
    pp.horizon = remaining if horizon is None else min(remaining, horizon)
    pp.discount = discount
    pp.ft_value = ft_value
    if mode == "long":
        pp.mip_gap = max(pp.mip_gap, 0.01)
    return pp
