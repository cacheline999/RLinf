"""Recipe B loss entry point for the local CPU runner."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, exp, fsum
from typing import Optional

from .recipe_b_record import (
    GAMMA,
    A4Record,
    Bootstrap,
    EpisodeSlot,
    Plan,
    RenderInputs,
    chunk_reward,
    execution_mask,
    finite,
    logprob,
    require,
    validate_record,
)
from .recipe_b_trajectory import (
    BehaviorBundle,
    ExecutorTrace,
    Ledger,
    RecordError,
    replay_executor_chunk,
)

Logprobs = tuple[Optional[float], ...]
ChunkKey = tuple[str, int]

GAE_LAMBDA = 1.0
PLANNER_MAX_TOKENS = 256
PLANNER_CLIP = (0.2, 0.28)
EXECUTOR_CLIP = (0.2, 0.2)
VALUE_CLIP = 0.2
HUBER_DELTA = 10.0
MOCK_PARITY_ATOL = 0.02


@dataclass(frozen=True)
class ExecutorScores:
    logprobs: Logprobs
    value: float


@dataclass(frozen=True)
class ReplayParity:
    planner_max: float = MOCK_PARITY_ATOL
    planner_q99: float = MOCK_PARITY_ATOL
    executor_atol: float = MOCK_PARITY_ATOL
    critic_atol: float = MOCK_PARITY_ATOL
    executor_reduced: bool = False

    def __post_init__(self):
        require(
            all(
                finite(value) and value >= 0
                for value in (
                    self.planner_max,
                    self.planner_q99,
                    self.executor_atol,
                    self.critic_atol,
                )
            )
            and self.planner_q99 <= self.planner_max
            and type(self.executor_reduced) is bool,
            "invalid frozen replay tolerance",
        )


@dataclass(frozen=True)
class FrozenScorers:
    bundle: BehaviorBundle
    render: Callable[[RenderInputs], tuple[int, ...]]
    planner: Callable[[RenderInputs, tuple[int, ...], tuple[int, ...]], Logprobs] | None
    executor: Callable[
        [ExecutorTrace, str, str | None, Mapping[str, object]], ExecutorScores
    ]
    bootstrap: Callable[[Bootstrap], float] | None
    parity: ReplayParity = ReplayParity()
    planner_for_plan: Callable[[Plan], Logprobs] | None = None
    bootstrap_for_slot: Callable[[EpisodeSlot], float] | None = None

    def __post_init__(self):
        require(
            (self.planner is None) != (self.planner_for_plan is None)
            and (self.bootstrap is None) != (self.bootstrap_for_slot is None),
            "provide exactly one frozen scorer per role",
        )


@dataclass(frozen=True)
class ScoreBatch:
    planner: Mapping[str, Logprobs]
    executor: Mapping[ChunkKey, ExecutorScores]


@dataclass(frozen=True)
class RatioLoss:
    ratio: float
    clipped_ratio: float
    unclipped_loss: float
    clipped_loss: float
    loss: float


@dataclass(frozen=True)
class PlannerRow:
    plan_id: str
    episode_id: str | None
    reset_state_id: str
    G: float | None
    baseline: float | None
    advantage: float
    served_old: Logprobs
    actor_old: Logprobs
    current: Logprobs
    record_mask: tuple[bool, ...]
    optimizer_mask: tuple[bool, ...]
    positions: tuple[RatioLoss | None, ...]


@dataclass(frozen=True)
class ExecutorRow:
    key: ChunkKey
    action_mask: tuple[bool, ...]
    logprob_mask: tuple[bool, ...]
    critic_mask: bool
    served_old: Logprobs
    actor_old: Logprobs
    current: Logprobs
    served_old_reduced: float
    actor_old_reduced: float
    current_reduced: float
    reward: float
    done: bool
    served_bootstrap: float
    bootstrap: float
    next_value: float
    served_old_value: float
    old_value: float
    current_value: float
    advantage: float
    returns: float
    policy: RatioLoss
    value_clipped: float
    value_loss_unclipped: float
    value_loss_clipped: float
    value_loss: float


@dataclass(frozen=True)
class NonKeep:
    step: int
    total: int
    executed_episode_ids: tuple[str, ...]
    service_failed_episode_ids: tuple[str, ...]
    fallback_episode_ids: tuple[str, ...]
    keep_episode_ids: tuple[str, ...]

    @property
    def numerator(self) -> int:
        return len(self.executed_episode_ids)

    @property
    def ratio(self) -> float:
        return self.numerator / self.total

    @property
    def passes_a7(self) -> bool:
        return 2 * self.numerator >= self.total


@dataclass(frozen=True)
class PlannerLoss:
    rows: tuple[PlannerRow, ...]
    denominator: int
    loss: float
    undersized_groups: tuple[str, ...]


@dataclass(frozen=True)
class ExecutorLoss:
    rows: tuple[ExecutorRow, ...]
    policy_denominator: int
    value_denominator: int
    policy_loss: float
    value_loss: float


@dataclass(frozen=True)
class Update:
    planner: PlannerLoss
    executor: ExecutorLoss
    non_keep: NonKeep


def _check_scores(scores: Logprobs, mask: tuple[bool, ...]) -> None:
    require(
        len(scores) == len(mask)
        and all(
            logprob(score) if used else score is None or logprob(score)
            for score, used in zip(scores, mask)
        ),
        "scorer logprob alignment or finite value",
    )


def _parity_gaps(
    served: Logprobs, actor: Logprobs, mask: tuple[bool, ...]
) -> tuple[float, ...]:
    _check_scores(actor, mask)
    return tuple(left - right for left, right, used in zip(served, actor, mask) if used)


def replay_record(
    record: A4Record, ledger: Ledger, frozen: FrozenScorers
) -> tuple[ScoreBatch, dict[str, float]]:
    """Score saved conditions against the committed old planner, executor and critic."""
    require(
        frozen.bundle == ledger.behavior_bundle(record.batch.attempt),
        "wrong frozen scorer bundle or policy versions",
    )
    validate_record(record, ledger, render_prompt=frozen.render)
    planner = {}
    executor = {}
    bootstraps = {}
    planner_gaps = []
    parity = frozen.parity
    for plan in record.plans:
        scores = (
            frozen.planner_for_plan(plan)
            if frozen.planner_for_plan is not None
            else frozen.planner(
                plan.render, plan.prompt_token_ids, plan.output_token_ids
            )
        )
        require(
            all(value is None or (logprob(value) and value <= 0) for value in scores),
            "invalid frozen planner score",
        )
        planner_gaps.extend(
            abs(gap)
            for gap in _parity_gaps(
                plan.behavior_logprobs, scores, plan.loss_token_mask
            )
        )
        planner[plan.plan_id] = scores
    if planner_gaps:
        planner_gaps.sort()
        q99 = planner_gaps[ceil(0.99 * len(planner_gaps)) - 1]
        require(
            planner_gaps[-1] <= parity.planner_max and q99 <= parity.planner_q99,
            "frozen served/actor logprob mismatch (planner)",
        )
    for episode in record.batch.episodes:
        for chunk in episode.chunks:

            def score_chunk(subgoal_id, subgoal_text, forward_inputs):
                return frozen.executor(
                    chunk.trace, subgoal_id, subgoal_text, forward_inputs
                )

            scores = replay_executor_chunk(chunk, score_chunk)
            gaps = _parity_gaps(
                chunk.trace.behavior_logprobs, scores.logprobs, chunk.trace.logprob_mask
            )
            gap = abs(fsum(gaps)) if parity.executor_reduced else max(map(abs, gaps))
            require(
                gap <= parity.executor_atol,
                "frozen served/actor executor logprob mismatch",
            )
            require(
                finite(scores.value)
                and abs(scores.value - chunk.trace.old_value) <= parity.critic_atol,
                "frozen old critic mismatch",
            )
            executor[episode.episode_id, chunk.chunk_ordinal] = scores
    for slot in record.slots:
        boundary_value = 0.0
        if slot.bootstrap is not None:
            boundary_value = (
                frozen.bootstrap_for_slot(slot)
                if frozen.bootstrap_for_slot is not None
                else frozen.bootstrap(deepcopy(slot.bootstrap))
            )
            require(
                finite(boundary_value)
                and abs(boundary_value - slot.bootstrap.old_value)
                <= parity.critic_atol,
                "frozen tail bootstrap mismatch",
            )
        bootstraps[slot.episode_id] = boundary_value
    return ScoreBatch(planner, executor), bootstraps


def _ratio_loss(
    current: float, old: float, advantage: float, clip: tuple[float, float]
) -> RatioLoss:
    try:
        ratio = exp(current - old)
    except OverflowError as error:
        raise RecordError("non-finite PPO ratio") from error
    clipped = min(1 + clip[1], max(1 - clip[0], ratio))
    raw_loss, clipped_loss = -ratio * advantage, -clipped * advantage
    require(all(map(finite, (ratio, raw_loss, clipped_loss))), "non-finite PPO loss")
    return RatioLoss(
        ratio, clipped, raw_loss, clipped_loss, max(raw_loss, clipped_loss)
    )


def _planner_loss(
    record: A4Record, old: ScoreBatch, current: ScoreBatch
) -> PlannerLoss:
    group_sizes = Counter(slot.reset_state_id for slot in record.slots)
    require(
        all(size == 4 for size in group_sizes.values()),
        "P0 requires scheduled reset quartets",
    )
    groups = defaultdict(list)
    for plan in record.plans:
        if plan.planner_eligible:
            groups[plan.reset_state_id].append(plan)
    rows = []
    for plan in record.plans:
        baseline = None
        advantage = 0.0
        if plan.planner_eligible and len(groups[plan.reset_state_id]) >= 2:
            peers = [
                peer.G
                for peer in groups[plan.reset_state_id]
                if peer.plan_id != plan.plan_id
            ]
            baseline = sum(peers) / len(peers)
            advantage = plan.G - baseline
        mask = tuple(used and baseline is not None for used in plan.loss_token_mask)
        actor_old = old.planner[plan.plan_id]
        online = current.planner[plan.plan_id]
        _check_scores(online, mask)
        positions = tuple(
            _ratio_loss(value, previous, advantage, PLANNER_CLIP) if used else None
            for value, previous, used in zip(online, actor_old, mask)
        )
        rows.append(
            PlannerRow(
                plan.plan_id,
                plan.episode_id,
                plan.reset_state_id,
                plan.G,
                baseline,
                advantage,
                plan.behavior_logprobs,
                actor_old,
                online,
                plan.loss_token_mask,
                mask,
                positions,
            )
        )
    denominator = sum(row.baseline is not None for row in rows) * PLANNER_MAX_TOKENS
    total = sum(
        position.loss
        for row in rows
        for position in row.positions
        if position is not None
    )
    undersized = tuple(sorted(reset for reset in group_sizes if len(groups[reset]) < 2))
    return PlannerLoss(
        tuple(rows),
        denominator,
        total / denominator if denominator else 0.0,
        undersized,
    )


def _huber(error: float) -> float:
    absolute = abs(error)
    return (
        0.5 * absolute**2
        if absolute <= HUBER_DELTA
        else HUBER_DELTA * (absolute - 0.5 * HUBER_DELTA)
    )


def reduce_chunk_logprobs(scores: Logprobs, mask: tuple[bool, ...]) -> float:
    return sum(score for score, used in zip(scores, mask) if used)


def _executor_loss(
    record: A4Record, old: ScoreBatch, current: ScoreBatch, bootstraps: dict[str, float]
) -> ExecutorLoss:
    rows = []
    served_bootstraps = {
        slot.episode_id: slot.bootstrap.old_value if slot.bootstrap else 0.0
        for slot in record.slots
    }
    for episode in record.batch.episodes:
        bootstrap = bootstraps[episode.episode_id]
        next_value, advantage = bootstrap, 0.0
        episode_rows = []
        for chunk in reversed(episode.chunks):
            key = (episode.episode_id, chunk.chunk_ordinal)
            actor_old, online = old.executor[key], current.executor[key]
            trace = chunk.trace
            _check_scores(online.logprobs, trace.logprob_mask)
            require(finite(online.value), "invalid current executor value")
            reward = chunk_reward(chunk)
            done = episode.first_done is not None and chunk is episode.chunks[-1]
            carry = 0.0 if done else GAMMA
            advantage = (
                reward
                + carry * next_value
                - actor_old.value
                + carry * GAE_LAMBDA * advantage
            )
            returns = advantage + actor_old.value
            served_reduced = reduce_chunk_logprobs(
                trace.behavior_logprobs, trace.logprob_mask
            )
            old_reduced = reduce_chunk_logprobs(actor_old.logprobs, trace.logprob_mask)
            current_reduced = reduce_chunk_logprobs(online.logprobs, trace.logprob_mask)
            clipped_value = actor_old.value + min(
                VALUE_CLIP, max(-VALUE_CLIP, online.value - actor_old.value)
            )
            raw_value_loss = _huber(online.value - returns)
            clipped_value_loss = _huber(clipped_value - returns)
            episode_rows.append(
                ExecutorRow(
                    key,
                    execution_mask(chunk),
                    trace.logprob_mask,
                    True,
                    trace.behavior_logprobs,
                    actor_old.logprobs,
                    online.logprobs,
                    served_reduced,
                    old_reduced,
                    current_reduced,
                    reward,
                    done,
                    served_bootstraps[episode.episode_id],
                    bootstrap,
                    next_value,
                    trace.old_value,
                    actor_old.value,
                    online.value,
                    advantage,
                    returns,
                    _ratio_loss(current_reduced, old_reduced, advantage, EXECUTOR_CLIP),
                    clipped_value,
                    raw_value_loss,
                    clipped_value_loss,
                    max(raw_value_loss, clipped_value_loss),
                )
            )
            next_value = actor_old.value
        rows.extend(reversed(episode_rows))
    count = len(rows)
    return ExecutorLoss(
        tuple(rows),
        count,
        count,
        sum(row.policy.loss for row in rows) / count if count else 0.0,
        sum(row.value_loss for row in rows) / count if count else 0.0,
    )


def _non_keep(record: A4Record) -> NonKeep:
    return NonKeep(
        record.step,
        len(record.slots),
        tuple(
            sorted(
                plan.episode_id
                for plan in record.plans
                if plan.episode_id is not None and plan.parse_status == "ok"
            )
        ),
        tuple(
            sorted(
                slot.episode_id
                for slot in record.slots
                if slot.service_failure is not None
            )
        ),
        tuple(
            sorted(
                plan.episode_id
                for plan in record.plans
                if plan.episode_id is not None
                and plan.parse_status in {"parse_failed", "length"}
            )
        ),
        tuple(
            sorted(
                plan.episode_id
                for plan in record.plans
                if plan.episode_id is not None and plan.parse_status == "keep"
            )
        ),
    )


def measure_non_keep(
    record: A4Record,
    ledger: Ledger,
    *,
    render_prompt: Callable[[RenderInputs], tuple[int, ...]],
) -> NonKeep:
    """Calculate A7 from validated allocated slots, including failed and fallback slots."""
    validate_record(record, ledger, render_prompt=render_prompt)
    return _non_keep(record)


def run_update(
    record: A4Record,
    ledger: Ledger,
    frozen: FrozenScorers,
    *,
    current: ScoreBatch | None = None,
    step_optimizers: bool = True,
    planner_optimizer: Callable[[PlannerLoss], None] | None = None,
    executor_optimizer: Callable[[ExecutorLoss], None] | None = None,
) -> Update:
    """Build the exact payload consumed by both local optimizer hooks.

    Pass step_optimizers=False to evaluate a separately scored no-op batch.
    Omitting current scores reports the frozen baseline without stepping either hook.
    """
    old, bootstraps = replay_record(record, ledger, frozen)
    online = old if current is None else current
    require(
        online.planner.keys() == old.planner.keys()
        and online.executor.keys() == old.executor.keys(),
        "current scores do not match record identities",
    )
    update = Update(
        _planner_loss(record, old, online),
        _executor_loss(record, old, online, bootstraps),
        _non_keep(record),
    )
    if current is not None and step_optimizers:
        if update.planner.denominator and planner_optimizer is not None:
            planner_optimizer(update.planner)
        if update.executor.policy_denominator and executor_optimizer is not None:
            executor_optimizer(update.executor)
    return update
