"""Executable CPU acceptance gates for the experiment 2 evidence manifest."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import ceil
from typing import Literal, Mapping

from .recipe_b_record import digest, finite, identity, logprob, require
from .recipe_b_trajectory import BehaviorBundle
from .recipe_b_update import NonKeep

SERVICES = ("planner", "executor")
LANES = ("recorded serve", "replay actor", "native")
FORMAL_ENDPOINT = (0, 8)
KINDS = {
    "planner": frozenset({"token", "logp"}),
    "executor": frozenset(
        {"model_action", "env_action", "logp", "reduced_logp", "old_value"}
    ),
}
TAIL_KINDS = {
    "planner": {"logp"},
    "executor": {"model_action", "env_action", "logp"},
}


@dataclass(frozen=True, order=True)
class Position:
    input_id: str
    kind: str
    index: tuple[int, ...]
    valid: bool = True
    tail: bool = False

    @property
    def key(self) -> tuple[str, str, tuple[int, ...]]:
        return self.input_id, self.kind, self.index


@dataclass(frozen=True)
class AbsoluteLimit:
    all_positions: float | None
    tail: float | None
    q99: float | None = None


@dataclass(frozen=True)
class ComparisonPlan:
    service: str
    dtype: str
    behavior_digest: str
    inputs_digest: str
    positions: tuple[Position, ...]
    limits: Mapping[str, AbsoluteLimit]
    env_action_ranges: tuple[float, ...] | None = None

    @property
    def policy_digest(self) -> str:
        return digest(
            (
                self.service,
                self.dtype,
                {
                    kind: (cap.all_positions, cap.tail, cap.q99)
                    for kind, cap in self.limits.items()
                },
                self.env_action_ranges,
            )
        )


@dataclass(frozen=True)
class Capture:
    lane: str
    capture_id: str
    dtype: str
    inputs_digest: str
    values: tuple[tuple[Position, int | float | None], ...]


@dataclass(frozen=True)
class PairError:
    left: str
    right: str
    kind: str
    max_abs: float
    max_tail_abs: float | None
    q99_abs: float


@dataclass(frozen=True)
class Comparison:
    service: str
    dtype: str
    behavior_digest: str
    inputs_digest: str
    policy_digest: str
    capture_ids: tuple[str, ...]
    checked_positions: int
    errors: tuple[PairError, ...]


def compare_positions(
    plan: ComparisonPlan, captures: tuple[Capture, ...]
) -> Comparison:
    """Compare all three independent captures against a predeclared grid and caps."""
    require(
        plan.service in SERVICES
        and identity(plan.dtype)
        and identity(plan.behavior_digest)
        and identity(plan.inputs_digest),
        "invalid comparison plan",
    )
    kinds = KINDS[plan.service]
    require(plan.limits.keys() == kinds - {"token"}, "missing or extra absolute limits")
    for kind, cap in plan.limits.items():
        if cap.all_positions is None:
            require(
                plan.service == "executor"
                and kind == "logp"
                and cap.tail is None
                and cap.q99 is None,
                "only executor per-action logp can be reported without a cap",
            )
            continue
        require(
            finite(cap.all_positions)
            and finite(cap.tail)
            and 0 <= cap.tail <= cap.all_positions
            and (
                cap.q99 is None or finite(cap.q99) and 0 <= cap.q99 <= cap.all_positions
            ),
            "invalid absolute or tail limit",
        )
    if plan.env_action_ranges is not None:
        require(
            plan.service == "executor"
            and len(plan.env_action_ranges) == 6
            and all(finite(scale) and scale > 0 for scale in plan.env_action_ranges),
            "expected six continuous LIBERO action ranges",
        )
    positions = set(plan.positions)
    require(
        len({position.key for position in positions}) == len(plan.positions),
        "duplicate planned position",
    )
    input_kinds: dict[str, set[str]] = {}
    tail_kinds: dict[str, set[str]] = {}
    for position in positions:
        require(
            identity(position.input_id)
            and position.kind in kinds
            and bool(position.index)
            and all(type(index) is int and index >= 0 for index in position.index)
            and type(position.valid) is bool
            and type(position.tail) is bool
            and (
                position.valid
                or (position.kind in {"logp", "token"} and not position.tail)
            ),
            "invalid position or mask",
        )
        observed = input_kinds.setdefault(position.input_id, set())
        if position.valid:
            observed.add(position.kind)
        if position.tail:
            tail_kinds.setdefault(position.input_id, set()).add(position.kind)
        if position.kind == "env_action" and plan.env_action_ranges is not None:
            require(
                len(position.index) == 2
                and position.index[1] <= len(plan.env_action_ranges),
                "invalid LIBERO action dimension",
            )
    require(
        bool(input_kinds)
        and all(observed == kinds for observed in input_kinds.values()),
        "missing required valid position kind",
    )
    require(
        all(
            TAIL_KINDS[plan.service] <= tail_kinds.get(input_id, set())
            for input_id in input_kinds
        ),
        "missing required tail positions",
    )
    require(
        tuple(capture.lane for capture in captures) == LANES
        and all(identity(capture.capture_id) for capture in captures)
        and len({capture.capture_id for capture in captures}) == len(LANES),
        "need three distinct capture identities in serve, actor, native order",
    )
    rows = {}
    for capture in captures:
        require(
            capture.dtype == plan.dtype and capture.inputs_digest == plan.inputs_digest,
            "dtype or input identity mismatch",
        )
        values = dict(capture.values)
        require(
            len(values) == len(capture.values) and values.keys() == positions,
            "capture position coverage or mask mismatch",
        )
        for position, value in values.items():
            if not position.valid:
                require(value is None, "masked position must be null")
            elif position.kind == "token":
                require(type(value) is int and value >= 0, "invalid chosen token")
            elif position.kind in {"logp", "reduced_logp"}:
                require(logprob(value), f"invalid logp at {position.key}")
            else:
                require(finite(value), f"nonfinite value at {position.key}")
        rows[capture.lane] = values

    results = []
    for left, right in combinations(LANES, 2):
        errors: dict[str, list[float]] = {kind: [] for kind in plan.limits}
        tails: dict[str, list[float]] = {kind: [] for kind in plan.limits}
        for position in plan.positions:
            if not position.valid:
                continue
            before, after = rows[left][position], rows[right][position]
            if position.kind == "token":
                require(before == after, f"chosen token mismatch at {position.key}")
                continue
            gap = abs(before - after)
            if position.kind == "env_action" and plan.env_action_ranges is not None:
                dim = position.index[1]
                if dim == len(plan.env_action_ranges):
                    require(gap == 0, f"discrete gripper mismatch at {position.key}")
                else:
                    gap /= plan.env_action_ranges[dim]
            cap = plan.limits[position.kind]
            require(
                cap.all_positions is None or gap <= cap.all_positions,
                f"absolute limit at {position.key}: {left} vs {right}",
            )
            if position.tail:
                require(
                    cap.tail is None or gap <= cap.tail,
                    f"tail limit at {position.key}: {left} vs {right}",
                )
                tails[position.kind].append(gap)
            errors[position.kind].append(gap)
        for kind in sorted(plan.limits):
            gaps = sorted(errors[kind])
            q99 = gaps[ceil(0.99 * len(gaps)) - 1]
            cap = plan.limits[kind].q99
            require(
                cap is None or q99 <= cap, f"Q99 limit for {kind}: {left} vs {right}"
            )
            results.append(
                PairError(
                    left, right, kind, gaps[-1], max(tails[kind], default=None), q99
                )
            )
    return Comparison(
        plan.service,
        plan.dtype,
        plan.behavior_digest,
        plan.inputs_digest,
        plan.policy_digest,
        tuple(capture.capture_id for capture in captures),
        sum(position.valid for position in positions),
        tuple(results),
    )


@dataclass(frozen=True)
class ActorUpdate:
    grad_norm: float
    param_delta: float
    frozen_before: str
    frozen_after: str

    @property
    def valid(self) -> bool:
        return (
            finite(self.grad_norm)
            and self.grad_norm > 0
            and finite(self.param_delta)
            and self.param_delta > 0
            and identity(self.frozen_before)
            and self.frozen_before == self.frozen_after
        )


@dataclass(frozen=True)
class StepEvidence:
    bundle: BehaviorBundle
    checkpoint_digest: str
    non_keep: NonKeep
    planner: ActorUpdate
    executor: ActorUpdate
    parity: tuple[Comparison, ...]
    next_batch_versions: BehaviorBundle | None = None


@dataclass(frozen=True)
class FormalProbe:
    endpoint: tuple[int, int]
    checkpoint_digests: tuple[str, str]
    votes: Mapping[str, tuple[tuple[str, bool], ...]]
    independent: bool


@dataclass(frozen=True)
class RunVerdict:
    status: Literal["passed", "short_run", "failed", "undercovered"]
    reason: str
    non_keep: tuple[NonKeep, ...]


def assess_run(
    steps: tuple[StepEvidence, ...],
    *,
    slots_per_step: int,
    base_digest: str,
    probe_ids: Mapping[str, tuple[str, ...]],
    comparison_policies: Mapping[str, str],
    formal: FormalProbe | None = None,
    failure: str | None = None,
) -> RunVerdict:
    """Stop on the fixed B0–B8 contract. Missing coverage and failed checks differ."""
    metrics = tuple(step.non_keep for step in steps)
    if failure is not None:
        return RunVerdict("failed", failure, metrics)
    if not (
        identity(base_digest)
        and type(slots_per_step) is int
        and slots_per_step > 0
        and probe_ids.keys() == set(SERVICES)
        and comparison_policies.keys() == set(SERVICES)
        and all(map(identity, comparison_policies.values()))
        and all(
            len(ids) == len(set(ids)) == 64 and all(map(identity, ids))
            for ids in probe_ids.values()
        )
    ):
        return RunVerdict("failed", "invalid preregistered evidence manifest", metrics)
    if len(steps) > FORMAL_ENDPOINT[1]:
        return RunVerdict("failed", "exceeded fixed endpoint B8", metrics)
    if formal is not None and formal.endpoint != FORMAL_ENDPOINT:
        return RunVerdict("failed", "formal endpoint must be B8−B0", metrics)

    publications = 0
    digests = {base_digest}
    behavior_digest = base_digest
    seen_captures = set()
    published_versions = {service: set() for service in SERVICES}
    for number, step in enumerate(steps, 1):
        metric = step.non_keep
        members = (
            metric.executed_episode_ids
            + metric.keep_episode_ids
            + metric.fallback_episode_ids
            + metric.service_failed_episode_ids
        )
        if (
            type(metric.step) is not int
            or metric.step != number
            or step.bundle.bundle_id != f"B{number}"
            or not all(
                map(identity, (step.checkpoint_digest, step.bundle.P, step.bundle.E))
            )
            or step.checkpoint_digest in digests
            or type(metric.total) is not int
            or metric.total != slots_per_step
            or len(members) != len(set(members))
            or len(members) != metric.total
            or not all(map(identity, members))
        ):
            return RunVerdict(
                "failed", f"invalid step or slot accounting at B{number}", metrics
            )
        digests.add(step.checkpoint_digest)
        if not metric.passes_a7:
            return RunVerdict("failed", f"non-keep below 50% at B{number}", metrics)
        if not (step.planner.valid and step.executor.valid):
            return RunVerdict("failed", f"invalid actor update at B{number}", metrics)
        names = tuple(row.service for row in step.parity)
        if len(set(names)) != len(names) or set(names) - set(SERVICES):
            return RunVerdict(
                "failed", f"invalid comparison services at B{number}", metrics
            )
        for row in step.parity:
            if (
                row.behavior_digest != behavior_digest
                or row.policy_digest != comparison_policies[row.service]
                or bool(seen_captures.intersection(row.capture_ids))
            ):
                return RunVerdict(
                    "failed",
                    f"stale capture or changed comparison policy at B{number}",
                    metrics,
                )
            seen_captures.update(row.capture_ids)
        behavior_digest = step.checkpoint_digest
        if step.next_batch_versions is not None:
            if step.next_batch_versions != step.bundle:
                return RunVerdict(
                    "failed", f"wrong next-batch versions at B{number}", metrics
                )
            if (
                step.bundle.P in published_versions["planner"]
                or step.bundle.E in published_versions["executor"]
            ):
                return RunVerdict(
                    "failed", f"reused published version at B{number}", metrics
                )
            published_versions["planner"].add(step.bundle.P)
            published_versions["executor"].add(step.bundle.E)
            publications += 1
    missing_parity = any(len(step.parity) != len(SERVICES) for step in steps)
    if len(steps) < FORMAL_ENDPOINT[1] and formal is not None:
        return RunVerdict("failed", "formal evidence has no committed B8", metrics)
    if formal is not None:
        if formal.checkpoint_digests != (base_digest, steps[-1].checkpoint_digest):
            return RunVerdict(
                "failed", "formal checkpoint identities do not match B0 and B8", metrics
            )
        if set(formal.votes) - set(SERVICES):
            return RunVerdict("failed", "unexpected formal probe service", metrics)
        for service, rows in formal.votes.items():
            names = tuple(name for name, _ in rows)
            if (
                len(names) != len(set(names))
                or set(names) - set(probe_ids[service])
                or any(type(vote) is not bool for _, vote in rows)
            ):
                return RunVerdict(
                    "failed", f"invalid formal probe votes for {service}", metrics
                )
            if (
                formal.independent is True
                and len(rows) == 64
                and sum(vote for _, vote in rows) < 43
            ):
                return RunVerdict(
                    "failed", f"formal probe below 43/64 for {service}", metrics
                )
    if len(steps) < 3 or publications < 2 or missing_parity:
        return RunVerdict("undercovered", "short-run evidence quota not met", metrics)
    if len(steps) < FORMAL_ENDPOINT[1]:
        return RunVerdict("short_run", "B8−B0 probe untested", metrics)
    if (
        formal is None
        or formal.independent is not True
        or any(len(formal.votes.get(service, ())) != 64 for service in SERVICES)
        or steps[-1].next_batch_versions is None
    ):
        return RunVerdict("undercovered", "formal evidence quota not met", metrics)
    return RunVerdict("passed", "B8−B0 and per-step gates passed", metrics)
