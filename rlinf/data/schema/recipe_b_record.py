"""Strict A4 admission for the CPU Recipe B runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import isfinite

from .recipe_b_trajectory import (
    Attempt,
    Chunk,
    EpisodeRecord,
    FirstDone,
    Ledger,
    RecordError,
    SealedBatch,
    Subgoal,
    VersionReportError,
    _prompt_snapshot,
    _require_versions,
    validate_batch,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordError(message)


def digest(value: object) -> str:
    """Canonical bytes for CPU fixtures and immutable request content."""
    try:
        return sha256(
            dumps(value, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    except (ValueError, TypeError) as error:
        raise RecordError("expected finite JSON-compatible saved inputs") from error


def finite(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def logprob(value: object) -> bool:
    return finite(value) and value != -9999.0


def identity(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def scoped_id(attempt: Attempt, label: str) -> str:
    return f"g{attempt.generation}/a{attempt.attempt_id}/{label}"


def token_ids(tokens: tuple[int, ...]) -> bool:
    return all(type(token) is int and token >= 0 for token in tokens)


@dataclass(frozen=True)
class Sampling:
    n: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 256
    logprobs_mode: str = "raw_logprobs"
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_p: float = 0.0
    token_constraints: tuple[int, ...] = ()


@dataclass(frozen=True)
class RenderInputs:
    task: str
    images: tuple[tuple[str, str], ...]
    prompt_template_id: str
    chat_template_revision: str
    processor_revision: str
    history: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    run_id: str
    attempt: Attempt
    bundle_id: str
    request_id: str
    plan_id: str
    sample_index: int
    episode_id: str | None
    env_id: str | None
    reset_state_id: str
    planner_adapter_name: str
    server_instance_id: str
    seed: int
    render: RenderInputs
    sampling: Sampling
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    scored_token_ids: tuple[int | None, ...]
    behavior_logprobs: tuple[float | None, ...]
    loss_token_mask: tuple[bool, ...]
    token_owners: tuple[str | None, ...]
    finish_reason: str
    stop_reason: int | str | None
    parse_status: str
    subgoals: tuple[Subgoal, ...]
    raw_budgets: tuple[int, ...]
    planner_eligible: bool
    ineligible_reason: str | None
    G: float | None
    first_done: FirstDone | None
    budget_token_positions: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class Bootstrap:
    subgoal: Subgoal
    forward_inputs: Mapping[str, object]
    input_digest: str
    old_value: float


@dataclass(frozen=True)
class EpisodeSlot:
    episode_id: str
    env_id: str
    reset_state_id: str
    service_failure: str | None = None
    bootstrap: Bootstrap | None = None


@dataclass(frozen=True)
class A4Record:
    run_id: str
    step: int
    batch: SealedBatch
    slots: tuple[EpisodeSlot, ...]
    plans: tuple[Plan, ...]


GAMMA = 0.99
B_MIN = 1
B_MAX = 48


def chunk_reward(chunk: Chunk) -> float:
    return sum(chunk.rewards[: chunk.valid_action_count])


def plan_return(episode: EpisodeRecord) -> float:
    return sum(
        GAMMA**ordinal * chunk_reward(chunk)
        for ordinal, chunk in enumerate(episode.chunks)
    )


def execution_mask(chunk: Chunk) -> tuple[bool, ...]:
    return tuple(slot < chunk.valid_action_count for slot in range(len(chunk.rewards)))


def _validate_trace(chunk: Chunk, width: int) -> None:
    trace = chunk.trace
    require(trace is not None, "missing executor trace")
    prefix = scoped_id(chunk.attempt, "")
    require(
        identity(trace.request_id)
        and trace.request_id.startswith(prefix)
        and len(trace.request_id) > len(prefix),
        "executor request scope",
    )
    require(
        all(map(identity, (trace.server_instance_id, trace.normalization_id))),
        "executor source identity",
    )
    require(
        trace.sampler == "flow_sde" and type(trace.seed) is int and trace.seed >= 0,
        "executor sampler or seed",
    )
    require(
        trace.input_digest == digest(chunk.forward_inputs),
        "changed executor conditioning or prompt mask",
    )
    require(
        type(trace.model_horizon) is int
        and type(trace.env_horizon) is int
        and trace.model_horizon >= trace.env_horizon == width,
        "executor horizons",
    )
    require(
        len(trace.chains) >= 2
        and bool(trace.denoise_inds)
        and bool(trace.noise)
        and all(
            type(index) is int and 0 <= index < len(trace.chains) - 1
            for index in trace.denoise_inds
        )
        and len(trace.denoise_inds) == len(set(trace.denoise_inds))
        and all(
            len(row) == len(trace.noise) and all(map(finite, row))
            for row in trace.chains
        )
        and all(map(finite, trace.noise)),
        "executor denoising trace",
    )
    for actions, horizon in (
        (trace.model_actions, trace.model_horizon),
        (trace.env_actions, trace.env_horizon),
    ):
        require(
            len(actions) == horizon
            and bool(actions[0])
            and all(
                len(row) == len(actions[0]) and all(map(finite, row)) for row in actions
            ),
            "executor action shape or value",
        )
    require(
        len(trace.behavior_logprobs) == trace.model_horizon
        and all(type(bit) is bool for bit in trace.logprob_mask)
        and trace.logprob_mask
        == (True,) * width + (False,) * (trace.model_horizon - width),
        "executor logprob crop mask",
    )
    require(
        all(
            logprob(value) if used else value is None or logprob(value)
            for value, used in zip(trace.behavior_logprobs, trace.logprob_mask)
        ),
        "invalid executor logprob",
    )
    require(finite(trace.old_value), "invalid executor old value")
    require(
        chunk.raw_rewards is not None
        and len(chunk.raw_rewards) == width
        and all(map(finite, chunk.raw_rewards)),
        "missing raw reward slots",
    )
    count = chunk.valid_action_count
    require(
        chunk.rewards[:count] == chunk.raw_rewards[:count],
        "effective reward differs from raw prefix",
    )
    actual = chunk.executed_action_count
    require(
        type(actual) is int and count <= actual <= width, "physical execution count"
    )
    require(
        not any(chunk.flags.terminated[actual:] + chunk.flags.truncated[actual:]),
        "done in unexecuted slot",
    )
    require(
        len(chunk.observation_slots) == actual
        and all(map(identity, chunk.observation_slots))
        and chunk.next_observation_digest == chunk.observation_slots[count - 1],
        "wrong first-done or boundary observation slot",
    )


def _validate_plan(plan: Plan, episode: EpisodeRecord | None) -> None:
    sampling = plan.sampling
    require(
        type(sampling.n) is int
        and sampling.n > 0
        and sampling == Sampling(n=sampling.n),
        "non-P0 sampling configuration",
    )
    require(
        type(plan.sample_index) is int and 0 <= plan.sample_index < sampling.n,
        "invalid choice index",
    )
    require(
        type(plan.seed) is int and plan.seed >= 0 and identity(plan.server_instance_id),
        "planner seed or instance",
    )
    render = plan.render
    require(
        not render.history
        and bool(render.images)
        and all(
            map(
                identity,
                (
                    render.task,
                    render.prompt_template_id,
                    render.chat_template_revision,
                    render.processor_revision,
                ),
            )
        ),
        "invalid reset render inputs",
    )
    for expected, frame_hex in render.images:
        try:
            frame = bytes.fromhex(frame_hex)
        except (ValueError, TypeError) as error:
            raise RecordError("invalid image bytes") from error
        require(
            bool(frame) and sha256(frame).hexdigest() == expected,
            "image reference digest mismatch",
        )
    require(
        bool(plan.prompt_token_ids)
        and token_ids(plan.prompt_token_ids)
        and token_ids(plan.output_token_ids)
        and len(plan.output_token_ids) <= sampling.max_tokens,
        "invalid planner token IDs",
    )
    require(
        plan.parse_status in {"ok", "keep", "parse_failed", "length"}
        and plan.finish_reason in {"stop", "length"}
        and (plan.parse_status == "length") == (plan.finish_reason == "length"),
        "plan finish/parse status",
    )
    require(
        plan.stop_reason is None
        or identity(plan.stop_reason)
        or (type(plan.stop_reason) is int and plan.stop_reason >= 0),
        "invalid stop reason",
    )
    goal_ids = {goal.subgoal_id for goal in plan.subgoals}
    require(
        len(goal_ids) == len(plan.subgoals)
        and all(
            identity(goal.subgoal_id) and goal.plan_id == plan.plan_id
            for goal in plan.subgoals
        ),
        "invalid parsed subgoal identities",
    )
    if plan.parse_status == "ok":
        require(
            1 <= len(plan.subgoals) <= 3
            and all(identity(goal.subgoal_text) for goal in plan.subgoals)
            and len(plan.raw_budgets) == len(plan.subgoals) - 1
            and all(type(raw) is int for raw in plan.raw_budgets)
            and tuple(goal.budget_chunks for goal in plan.subgoals)
            == tuple(min(B_MAX, max(B_MIN, raw)) for raw in plan.raw_budgets) + (None,)
            and all(type(goal.budget_chunks) is int for goal in plan.subgoals[:-1]),
            "invalid clamped subgoal schedule",
        )
    else:
        require(
            not plan.raw_budgets
            and len(plan.subgoals) == 1
            and plan.subgoals[0].subgoal_text is None
            and plan.subgoals[0].budget_chunks is None,
            "task-only fallback schedule",
        )
    active = set()
    if episode is None:
        require(
            plan.env_id is None and plan.G is None and plan.first_done is None,
            "unexecuted choice has trajectory fields",
        )
    else:
        require(
            finite(plan.G)
            and plan.G == plan_return(episode)
            and plan.first_done == episode.first_done,
            "plan return or done attribution",
        )
        expected_schedule = tuple(
            goal
            for goal in plan.subgoals
            for _ in range(goal.budget_chunks or len(episode.chunks))
        )[: len(episode.chunks)]
        require(
            tuple(chunk.subgoal for chunk in episode.chunks) == expected_schedule,
            "executed subgoal schedule mismatch",
        )
        active = {chunk.subgoal.subgoal_id for chunk in episode.chunks}
    reason = (
        "unexecuted"
        if episode is None
        else (None if plan.parse_status in {"ok", "keep"} else plan.parse_status)
    )
    require(
        plan.planner_eligible is (reason is None) and plan.ineligible_reason == reason,
        "planner eligibility mismatch",
    )
    require(
        len(plan.output_token_ids)
        == len(plan.behavior_logprobs)
        == len(plan.scored_token_ids)
        == len(plan.loss_token_mask)
        == len(plan.token_owners),
        "planner token/logprob alignment length",
    )
    require(
        len(plan.budget_token_positions) == len(plan.raw_budgets),
        "missing budget token positions",
    )
    budget_positions = set()
    for goal, raw, positions in zip(
        plan.subgoals, plan.raw_budgets, plan.budget_token_positions
    ):
        require(bool(positions), "missing budget token positions")
        for position in positions:
            require(
                type(position) is int
                and 0 <= position < len(plan.output_token_ids)
                and position not in budget_positions,
                "invalid budget token position",
            )
            budget_positions.add(position)
            owner = goal.subgoal_id if raw == goal.budget_chunks else None
            require(
                plan.token_owners[position] == owner,
                "clamped budget token has wrong loss owner",
            )
    for token, scored, value, used, owner in zip(
        plan.output_token_ids,
        plan.scored_token_ids,
        plan.behavior_logprobs,
        plan.loss_token_mask,
        plan.token_owners,
    ):
        require(owner is None or owner in goal_ids, "unknown loss token owner")
        require(
            not (
                type(plan.stop_reason) is int
                and token == plan.stop_reason
                and owner is not None
            ),
            "control stop token has loss owner",
        )
        require(
            used is (plan.planner_eligible and owner in active),
            "planner loss token mask mismatch",
        )
        require(
            (scored is None and value is None and not used)
            or (
                type(scored) is int
                and scored == token
                and logprob(value)
                and value <= 0
            ),
            "invalid or misaligned chosen-token score",
        )
    require(
        not plan.planner_eligible or any(plan.loss_token_mask),
        "eligible plan has no loss tokens",
    )


def validate_record(
    record: A4Record,
    ledger: Ledger,
    *,
    render_prompt: Callable[[RenderInputs], tuple[int, ...]],
) -> None:
    batch = record.batch
    slots = {slot.episode_id: slot for slot in record.slots}
    require(
        identity(record.run_id) and type(record.step) is int and record.step >= 0,
        "invalid run or step",
    )
    require(
        all(
            type(part) is int and part >= 0
            for part in (batch.attempt.generation, batch.attempt.attempt_id)
        ),
        "invalid attempt identity",
    )
    require(
        batch.chunk_width == 10 and 0 < len(slots) == len(record.slots),
        "invalid P0 slots or chunk width",
    )
    for slot in record.slots:
        require(
            all(map(identity, (slot.episode_id, slot.env_id, slot.reset_state_id))),
            "invalid scheduled slot identity",
        )
        require(
            slot.service_failure is None
            or (identity(slot.service_failure) and slot.bootstrap is None),
            "invalid service failure slot",
        )
    require(
        {episode.episode_id for episode in batch.episodes}
        == {slot.episode_id for slot in record.slots if slot.service_failure is None},
        "scheduled episodes missing or misclassified",
    )
    validate_batch(
        batch,
        ledger,
        open_episodes=frozenset(
            slot.episode_id for slot in record.slots if slot.bootstrap
        ),
        allow_empty=True,
    )
    episodes = {episode.episode_id: episode for episode in batch.episodes}
    bundle = ledger.behavior_bundle(batch.attempt)
    requests = {}
    choices = set()
    plan_ids = set()
    linked = set()
    for plan in record.plans:
        require(
            (plan.run_id, plan.attempt, plan.bundle_id)
            == (record.run_id, batch.attempt, batch.bundle_id),
            "plan mixes run, bundle or attempt",
        )
        require(
            all(
                identity(identifier)
                and identifier.startswith(scoped_id(batch.attempt, ""))
                and identifier != scoped_id(batch.attempt, "")
                for identifier in (plan.request_id, plan.plan_id)
            ),
            "planner request or plan scope",
        )
        try:
            _require_versions(bundle, plan.planner_adapter_name, bundle.E)
        except VersionReportError as error:
            ledger.discard_attempt(batch.attempt, str(error))
            raise
        key = (plan.request_id, plan.sample_index)
        require(
            key not in choices and plan.plan_id not in plan_ids,
            "duplicate response choice or plan ID",
        )
        choices.add(key)
        plan_ids.add(plan.plan_id)
        request = (
            plan.render,
            plan.sampling,
            plan.prompt_token_ids,
            plan.server_instance_id,
            plan.reset_state_id,
            plan.seed,
        )
        require(
            requests.setdefault(plan.request_id, request) == request,
            "request choices disagree on shared fields",
        )
        episode = episodes.get(plan.episode_id)
        require(
            plan.episode_id is None
            or (episode is not None and plan.episode_id not in linked),
            "unexpected or repeated reset plan",
        )
        _validate_plan(plan, episode)
        require(
            render_prompt(plan.render) == plan.prompt_token_ids,
            "saved expanded prompt differs from rendered reset inputs",
        )
        if plan.episode_id is not None:
            linked.add(plan.episode_id)
            slot = slots[plan.episode_id]
            require(
                (plan.env_id, plan.reset_state_id)
                == (slot.env_id, slot.reset_state_id),
                "plan slot identity mismatch",
            )
            if slot.bootstrap:
                _prompt_snapshot(slot.bootstrap.forward_inputs)
                last = episode.chunks[-1]
                active = (
                    plan.subgoals.index(last.subgoal)
                    if last.subgoal in plan.subgoals
                    else -1
                )
                require(active >= 0, "bootstrap subgoal outside the plan")
                budget = last.subgoal.budget_chunks
                next_goal = (
                    plan.subgoals[active + 1]
                    if budget is not None
                    and episode.segments[-1].chunk_range[1]
                    - episode.segments[-1].chunk_range[0]
                    == budget
                    else last.subgoal
                )
                require(
                    slot.bootstrap.subgoal == next_goal
                    and finite(slot.bootstrap.old_value)
                    and slot.bootstrap.input_digest
                    == digest(slot.bootstrap.forward_inputs)
                    and slot.bootstrap.forward_inputs.get("observation_digest")
                    == last.next_observation_digest,
                    "wrong open-boundary bootstrap",
                )
    require(linked == episodes.keys(), "executed episode missing its reset plan")
    planner_request_ids = set(requests)
    for episode in episodes.values():
        for ordinal, chunk in enumerate(episode.chunks):
            _validate_trace(chunk, batch.chunk_width)
            require(
                chunk.trace.request_id not in planner_request_ids,
                "duplicate request response",
            )
            planner_request_ids.add(chunk.trace.request_id)
            if ordinal:
                require(
                    chunk.forward_inputs.get("observation_digest")
                    == episode.chunks[ordinal - 1].next_observation_digest,
                    "chunk observation chain mismatch",
                )
