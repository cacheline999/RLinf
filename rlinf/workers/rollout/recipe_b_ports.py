"""Service boundaries for synchronous Recipe B. Adapters own model and wire IO."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from rlinf.data.schema.recipe_b_acceptance import (
    ActorUpdate,
    Capture,
    ComparisonPlan,
    FormalProbe,
)
from rlinf.data.schema.recipe_b_record import A4Record, RenderInputs, Sampling, digest
from rlinf.data.schema.recipe_b_recovery import ActorState, Checkpoint, Replica
from rlinf.data.schema.recipe_b_requests import Request
from rlinf.data.schema.recipe_b_trajectory import (
    BehaviorBundle,
    ExecutorTrace,
    StepFlags,
    Subgoal,
)
from rlinf.data.schema.recipe_b_update import (
    ExecutorLoss,
    FrozenScorers,
    PlannerLoss,
    ScoreBatch,
)


@dataclass(frozen=True)
class ResetSlot:
    env_id: str
    reset_state_id: str
    seed: int


@dataclass(frozen=True)
class Reset:
    render: RenderInputs
    observation: object


@dataclass(frozen=True)
class PlannerInput:
    version: str
    render: RenderInputs
    prompt_token_ids: tuple[int, ...]
    sampling: Sampling
    seed: int


@dataclass(frozen=True)
class Choice:
    version: str
    sample_index: int
    output_token_ids: tuple[int, ...]
    scored_token_ids: tuple[int | None, ...]
    behavior_logprobs: tuple[float | None, ...]
    finish_reason: str
    stop_reason: int | str | None
    parse_status: Literal["ok", "keep", "parse_failed", "length"]
    texts: tuple[str, ...]
    raw_budgets: tuple[int, ...]
    token_stages: tuple[int | None, ...]
    budget_token_positions: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class ExecutorInput:
    version: str
    subgoal: Subgoal
    forward_inputs: Mapping[str, object]
    seed: int


@dataclass(frozen=True)
class ActionChunk:
    version: str
    trace: ExecutorTrace


@dataclass(frozen=True)
class ChunkReceipt:
    valid_action_count: int
    executed_action_count: int
    flags: StepFlags
    successes: tuple[bool, ...]
    observations: tuple[object, ...]


class Environment(Protocol):
    @property
    def wave_size(self) -> int: ...

    def reset_wave(self, requests: Mapping[str, ResetSlot]) -> Mapping[str, Reset]: ...

    def step_chunks(
        self,
        actions: Mapping[str, tuple[tuple[float, ...], ...]],
        before_step: Callable[[str, int], None],
    ) -> Mapping[str, ChunkReceipt]:
        """Step active episode IDs, fencing each physical dispatch individually."""
        ...


Input = TypeVar("Input", contravariant=True)
Output = TypeVar("Output", covariant=True)


@dataclass(frozen=True)
class Delivery(Generic[Output]):
    request: Request
    status: Literal["completed", "pending", "expired", "failed", "unknown"]
    value: Output | None = None


class Endpoint(Protocol[Input, Output]):
    instance_id: str
    deduplicates: bool

    def submit(self, request: Request, payload: Input) -> Delivery[Output]: ...

    def submit_many(
        self, submissions: tuple[tuple[Request, Input], ...]
    ) -> Mapping[str, Delivery[Output]]:
        """Submit independent draws and return available replies keyed by request ID."""
        ...

    def query(self, request: Request) -> Delivery[Output]: ...
    def resend(self, request: Request, payload: Input) -> Delivery[Output]: ...


Reports = Mapping[str, Mapping[int, Replica]]


class Services(Protocol):
    planner: Endpoint[PlannerInput, Choice]
    executor: Endpoint[ExecutorInput, ActionChunk]

    def install(self, checkpoint: Checkpoint) -> Reports:
        """Load both versions and return actual per-rank version, weights and probe."""
        ...

    def render(self, inputs: RenderInputs) -> tuple[int, ...]: ...

    def condition(
        self, task: str, observation: object, subgoal: Subgoal
    ) -> Mapping[str, object]: ...


@dataclass(frozen=True)
class TrainedActor:
    state: ActorState | None
    policy: ActorUpdate
    critic: ActorUpdate | None = None
    parameter_digest: str | None = None

    @property
    def model_identity(self) -> str:
        return self.parameter_digest if self.state is None else digest(self.state.model)


class Learners(Protocol):
    def restore(self, checkpoint: Checkpoint) -> None: ...

    def freeze(self, checkpoint: Checkpoint, record: A4Record) -> FrozenScorers:
        """Bind immutable old actor and critic weights for this entire step."""
        ...

    def score(self, record: A4Record) -> ScoreBatch:
        """Score saved inputs with current actors, independently of frozen scoring."""
        ...

    def train_planner(self, record: A4Record, loss: PlannerLoss) -> TrainedActor: ...
    def train_executor(self, record: A4Record, loss: ExecutorLoss) -> TrainedActor: ...

    def checkpoint_candidate(
        self,
        step: int,
        bundle: BehaviorBundle,
        planner: TrainedActor,
        executor: TrainedActor,
    ) -> Checkpoint: ...


class EvidenceSource(Protocol):
    def capture(
        self, lane: str, plan: ComparisonPlan, record: A4Record, checkpoint: Checkpoint
    ) -> Capture:
        """Run the named actor/native implementation on the saved trace."""
        ...

    def formal(
        self,
        base: Checkpoint,
        end: Checkpoint,
        probe_ids: Mapping[str, tuple[str, ...]],
    ) -> FormalProbe | None: ...
