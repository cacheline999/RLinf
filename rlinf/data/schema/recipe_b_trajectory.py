"""Recipe B collection, validation, and executor replay conditioning."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from typing import Literal, Protocol, TypeVar


class RecordError(ValueError):
    """A collection input or a finished record violates the contract."""


class VersionReportError(RecordError):
    """A service version report caused the collecting attempt to be discarded."""


@dataclass(frozen=True)
class Attempt:
    generation: int
    attempt_id: int


@dataclass(frozen=True)
class BehaviorBundle:
    bundle_id: str
    P: str
    E: str


class Ledger(Protocol):
    def behavior_bundle(self, attempt: Attempt) -> BehaviorBundle:
        """Resolve started -> committed behavior bundle. Reject discarded attempts."""
        ...

    def discard_attempt(self, attempt: Attempt, reason: str) -> None:
        """Record the discard for the entire collecting attempt."""
        ...


@dataclass(frozen=True)
class Subgoal:
    plan_id: str
    subgoal_id: str
    subgoal_text: str | None
    budget_chunks: int | None


@dataclass(frozen=True)
class StepFlags:
    source: Literal["pre_fold", "chunk_tail"]
    terminated: Sequence[bool]
    truncated: Sequence[bool]


@dataclass(frozen=True)
class FirstDone:
    env_step: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class ExecutorTrace:
    request_id: str
    server_instance_id: str
    input_digest: str
    normalization_id: str
    sampler: str
    seed: int
    chains: tuple[tuple[float, ...], ...]
    denoise_inds: tuple[int, ...]
    noise: tuple[float, ...]
    model_actions: tuple[tuple[float, ...], ...]
    env_actions: tuple[tuple[float, ...], ...]
    model_horizon: int
    env_horizon: int
    logprob_mask: tuple[bool, ...]
    behavior_logprobs: tuple[float | None, ...]
    old_value: float


@dataclass(frozen=True)
class Chunk:
    episode_id: str
    chunk_ordinal: int
    attempt: Attempt
    bundle_id: str
    subgoal: Subgoal
    rewards: tuple[float, ...]
    valid_action_count: int
    flags: StepFlags
    forward_inputs: Mapping[str, object]
    planner_adapter_name: str | None
    executor_version: str | None
    trace: ExecutorTrace | None = None
    raw_rewards: tuple[float, ...] | None = None
    executed_action_count: int | None = None
    observation_slots: tuple[str, ...] = ()
    next_observation_digest: str | None = None


@dataclass(frozen=True)
class Segment:
    subgoal: Subgoal
    chunk_range: tuple[int, int]
    env_step_range: tuple[int, int]
    rewards: tuple[float, ...]


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: str
    chunks: tuple[Chunk, ...]
    segments: tuple[Segment, ...]
    first_done: FirstDone | None


@dataclass(frozen=True)
class SealedBatch:
    attempt: Attempt
    bundle_id: str
    chunk_width: int
    episodes: tuple[EpisodeRecord, ...]
    schema_version: int = 1


def _require_versions(
    bundle: BehaviorBundle,
    planner_adapter_name: str | None,
    executor_version: str | None,
) -> None:
    for service, report, expected in (
        ("planner", planner_adapter_name, bundle.P),
        ("executor", executor_version, bundle.E),
    ):
        if not report:
            raise VersionReportError(f"missing {service} version report")
        if report != expected:
            raise VersionReportError(
                f"{service} version report does not match behavior bundle {bundle.bundle_id}"
            )


def _first_done(chunk: Chunk, width: int, env_start: int) -> FirstDone | None:
    flags = chunk.flags
    count = chunk.valid_action_count
    if flags.source != "pre_fold":
        raise RecordError("pre-fold flags required; chunk-tail flags are lossy")
    if len(chunk.rewards) != width or not (
        len(flags.terminated) == len(flags.truncated) == width
    ):
        raise RecordError("pre-fold flags and rewards must cover every action slot")
    if type(count) is not int or not 1 <= count <= width:
        raise RecordError("valid_action_count must describe a nonempty prefix")
    if not all(type(reward) in (int, float) and isfinite(reward) for reward in chunk.rewards):
        raise RecordError("rewards must be finite numbers")
    if any(reward != 0 for reward in chunk.rewards[count:]):
        raise RecordError("nonzero reward in an invalid action slot")

    first_done = None
    for slot, (terminated, truncated) in enumerate(
        zip(flags.terminated, flags.truncated)
    ):
        if type(terminated) is not bool or type(truncated) is not bool:
            raise RecordError("pre-fold flags must be per-action booleans")
        if first_done is None and (terminated or truncated):
            if slot + 1 != count:
                raise RecordError(
                    "raw first-done slot disagrees with valid_action_count"
                )
            first_done = FirstDone(env_start + slot, terminated, truncated)
    if first_done is None and count != width:
        raise RecordError("partial valid prefix requires a raw first-done event")
    return first_done


def _valid_rewards(chunks: Sequence[Chunk]) -> tuple[float, ...]:
    return tuple(
        reward
        for chunk in chunks
        for reward in chunk.rewards[: chunk.valid_action_count]
    )


def _segments(chunks: Sequence[Chunk]) -> tuple[Segment, ...]:
    segments = []
    chunk_start = env_start = 0
    for subgoal, group in groupby(chunks, key=lambda chunk: chunk.subgoal):
        group_chunks = tuple(group)
        rewards = _valid_rewards(group_chunks)
        chunk_end = chunk_start + len(group_chunks)
        env_end = env_start + len(rewards)
        segments.append(
            Segment(subgoal, (chunk_start, chunk_end), (env_start, env_end), rewards)
        )
        chunk_start, env_start = chunk_end, env_end
    return tuple(segments)


class TrajectoryRecorder:
    """Collect completed episodes for one ledger-backed attempt, then seal once."""

    def __init__(self, ledger: Ledger, attempt: Attempt, *, chunk_width: int):
        if type(chunk_width) is not int or chunk_width < 1:
            raise RecordError("chunk width must be positive")
        self._ledger = ledger
        self._attempt = attempt
        self._bundle = ledger.behavior_bundle(attempt)
        self._width = chunk_width
        self._chunks: dict[str, list[Chunk]] = {}
        self._ends: dict[str, FirstDone] = {}
        self._discarded = self._sealed = False

    def _require_open(self) -> None:
        if self._discarded:
            raise VersionReportError("collecting attempt was discarded")
        if self._sealed:
            raise RecordError("batch was already sealed")

    # Capture and tag the raw arrays in LiberoEnv.chunk_step
    # (rlinf/envs/sim/libero/libero_env.py) before the tail-folding branch. Carry
    # them and the training valid_action_mask through EnvWorker.env_interact_step
    # (rlinf/workers/env/env_worker.py) for the joint runner's call below.
    # Pi0RL._predict_train (rlinf/models/embodiment/openpi/tasks/rl.py) provides
    # the executor's tokenized_prompt and tokenized_prompt_mask in forward_inputs.
    def record_chunk(
        self,
        *,
        episode_id: str,
        subgoal: Subgoal,
        rewards: Sequence[float],
        valid_action_count: int,
        flags: StepFlags,
        forward_inputs: Mapping[str, object],
        planner_adapter_name: str | None = None,
        executor_version: str | None = None,
        trace: ExecutorTrace | None = None,
        executed_action_count: int | None = None,
        observation_slots: Sequence[str] = (),
        next_observation_digest: str | None = None,
    ) -> None:
        """Append one environment row. Supply the count independently of flags."""
        self._require_open()
        try:
            _require_versions(self._bundle, planner_adapter_name, executor_version)
        except VersionReportError as error:
            self._discarded = True
            self._chunks.clear()
            self._ends.clear()
            self._ledger.discard_attempt(self._attempt, str(error))
            raise

        if episode_id in self._ends:
            raise RecordError("chunk follows the episode's first-done event")
        chunks = self._chunks.get(episode_id, [])
        chunk = Chunk(
            episode_id=episode_id,
            chunk_ordinal=len(chunks),
            attempt=self._attempt,
            bundle_id=self._bundle.bundle_id,
            subgoal=subgoal,
            rewards=(
                tuple(rewards[:valid_action_count]) + (0,) * (self._width - valid_action_count)
                if executed_action_count is not None
                and type(valid_action_count) is int
                and 1 <= valid_action_count <= self._width
                and len(rewards) == self._width
                else tuple(rewards)
            ),
            valid_action_count=valid_action_count,
            flags=StepFlags(
                flags.source, tuple(flags.terminated), tuple(flags.truncated)
            ),
            forward_inputs=_prompt_snapshot(forward_inputs),
            planner_adapter_name=planner_adapter_name,
            executor_version=executor_version,
            trace=deepcopy(trace),
            raw_rewards=tuple(rewards) if executed_action_count is not None else None,
            executed_action_count=executed_action_count,
            observation_slots=tuple(observation_slots),
            next_observation_digest=next_observation_digest,
        )
        first_done = _first_done(chunk, self._width, sum(row.valid_action_count for row in chunks))
        chunks.append(chunk)
        self._chunks[episode_id] = chunks
        if first_done is not None:
            self._ends[episode_id] = first_done

    def seal(self, *, open_episodes: frozenset[str] = frozenset()) -> SealedBatch:
        """Build segment rows from the observed chunks and validate before admission."""
        self._require_open()
        if self._chunks.keys() - self._ends.keys() != open_episodes:
            raise RecordError("each episode requires a first-done event or explicit open boundary")
        batch = SealedBatch(
            self._attempt,
            self._bundle.bundle_id,
            self._width,
            tuple(
                EpisodeRecord(
                    episode_id, tuple(chunks), _segments(chunks), self._ends.get(episode_id)
                )
                for episode_id, chunks in self._chunks.items()
            ),
        )
        validate_batch(batch, self._ledger, open_episodes=open_episodes)
        self._sealed = True
        return batch


def validate_batch(
    batch: SealedBatch, ledger: Ledger, *, open_episodes: frozenset[str] = frozenset(),
    allow_empty: bool = False,
) -> None:
    """Raise on invalid records and mark the attempt discarded on bad reports."""
    bundle = ledger.behavior_bundle(batch.attempt)
    if (type(batch.schema_version) is not int or batch.schema_version != 1
        or type(batch.chunk_width) is not int or batch.chunk_width < 1
        or (not batch.episodes and not allow_empty)):
        raise RecordError(
            "expected a nonempty schema-version-1 batch with positive width"
        )
    if batch.bundle_id != bundle.bundle_id:
        raise RecordError("batch bundle is not the attempt's committed behavior bundle")
    episode_ids = set()
    for episode in batch.episodes:
        if episode.episode_id in episode_ids or not episode.chunks:
            raise RecordError("expected unique, nonempty episodes")
        episode_ids.add(episode.episode_id)
        prefix = [0]
        first_done = None
        for ordinal, chunk in enumerate(episode.chunks):
            if (chunk.attempt, chunk.bundle_id) != (batch.attempt, batch.bundle_id):
                raise RecordError(
                    "chunk mixes a behavior bundle or attempt into the sealed batch"
                )
            try:
                _require_versions(
                    bundle, chunk.planner_adapter_name, chunk.executor_version
                )
            except VersionReportError as error:
                ledger.discard_attempt(batch.attempt, str(error))
                raise
            if (chunk.episode_id, chunk.chunk_ordinal) != (episode.episode_id, ordinal):
                raise RecordError("chunk has the wrong episode identity or ordinal")
            if first_done is not None:
                raise RecordError("chunk follows the episode's first-done event")
            _prompt_snapshot(chunk.forward_inputs)
            first_done = _first_done(chunk, batch.chunk_width, prefix[-1])
            prefix.append(prefix[-1] + chunk.valid_action_count)
        if (first_done is None) != (episode.episode_id in open_episodes) or episode.first_done != first_done:
            raise RecordError(
                "episode first-done index or flag pair disagrees with raw flags"
            )

        next_chunk = 0
        subgoal_ids = set()
        plan_id = episode.chunks[0].subgoal.plan_id
        for segment in episode.segments:
            start, end = segment.chunk_range
            if start != next_chunk or not start < end <= len(episode.chunks):
                raise RecordError("segment chunk ranges must tile the episode")
            chunks = episode.chunks[start:end]
            subgoal = segment.subgoal
            if (
                subgoal.plan_id != plan_id
                or subgoal.subgoal_id in subgoal_ids
                or any(chunk.subgoal != subgoal for chunk in chunks)
            ):
                raise RecordError("chunk-to-segment subgoal join is invalid")
            if segment.env_step_range != (prefix[start], prefix[end]):
                raise RecordError(
                    "segment env-step endpoints disagree with cumulative valid counts"
                )
            if segment.rewards != _valid_rewards(chunks):
                raise RecordError(
                    "segment rewards must equal the joined valid-slot rewards"
                )
            subgoal_ids.add(subgoal.subgoal_id)
            next_chunk = end
        if next_chunk != len(episode.chunks):
            raise RecordError("segment chunk ranges must tile the episode")
    if not open_episodes <= episode_ids:
        raise RecordError("unknown open episode")


def _prompt_snapshot(forward_inputs: Mapping[str, object]) -> dict[str, object]:
    try:
        tokens = forward_inputs["tokenized_prompt"]
        mask = forward_inputs["tokenized_prompt_mask"]
    except KeyError as error:
        raise RecordError(f"missing executor prompt input {error}") from error
    if isinstance(tokens, (tuple, list)) or isinstance(mask, (tuple, list)):
        if not (isinstance(tokens, (tuple, list)) and isinstance(mask, (tuple, list))
                and len(tokens) == len(mask) and tokens):
            raise RecordError("executor prompt mask shape mismatch")
        row_width = len(tokens[0]) if isinstance(tokens[0], (tuple, list)) else 0
        for token_row, mask_row in zip(tokens, mask):
            if not (isinstance(token_row, (tuple, list)) and isinstance(mask_row, (tuple, list))
                    and len(token_row) == len(mask_row) == row_width and token_row
                    and all(type(token) is int and token >= 0 for token in token_row)
                    and all(type(bit) is bool for bit in mask_row) and any(mask_row)):
                raise RecordError("executor prompt mask shape or dtype mismatch")
    elif (getattr(tokens, "shape", None) is None or tokens.shape != getattr(mask, "shape", None)
          or len(tokens.shape) != 2 or not all(tokens.shape)
          or str(getattr(mask, "dtype", "")) not in {"bool", "torch.bool"}
          or str(getattr(tokens, "dtype", "")).removeprefix("torch.") not in {"int32", "int64"}
          or not (tokens >= 0).all().item() or not mask.any(-1).all().item()):
        raise RecordError("executor prompt mask shape or dtype mismatch")
    return deepcopy(dict(forward_inputs))


ReplayResult = TypeVar("ReplayResult")


# Pi0RL._observation_from_forward_inputs (rlinf/models/embodiment/openpi/tasks/rl.py)
# accepts saved prompt tensors. apply_input_transform in
# rlinf/models/embodiment/openpi/transforms/apply.py preserves them in replay.
def replay_executor_chunk(
    chunk: Chunk, executor: Callable[..., ReplayResult]
) -> ReplayResult:
    """Send the executor the collected subgoal and saved forward inputs."""
    return executor(
        subgoal_id=chunk.subgoal.subgoal_id,
        subgoal_text=chunk.subgoal.subgoal_text,
        forward_inputs=_prompt_snapshot(chunk.forward_inputs),
    )
