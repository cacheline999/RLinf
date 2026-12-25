"""Deterministic service, env, and frozen actor fixtures for experiment 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from json import dumps
from math import log

from rlinf.data.schema.recipe_b_record import (
    A4Record,
    Bootstrap,
    EpisodeSlot,
    Plan,
    RenderInputs,
    Sampling,
    digest,
    scoped_id,
)
from rlinf.data.schema.recipe_b_trajectory import (
    Attempt,
    BehaviorBundle,
    ExecutorTrace,
    RecordError,
    SealedBatch,
    StepFlags,
    Subgoal,
    TrajectoryRecorder,
    VersionReportError,
)
from rlinf.data.schema.recipe_b_update import (
    ExecutorScores,
    FrozenScorers,
    ScoreBatch,
    replay_record,
    run_update,
)

ATTEMPT = Attempt(3, 25)
BUNDLE = BehaviorBundle("N", "planner-old", "executor-old")
FRAMES = (bytes.fromhex("010203"), bytes.fromhex("040506"))
RENDER = RenderInputs(
    "Lift the cup onto the tray",
    tuple((sha256(frame).hexdigest(), frame.hex()) for frame in FRAMES),
    "task-v1",
    "chat-v2",
    "processor-v3",
)
EXPANDED = (7, 1, 2, 3, 4, 5, 6, 8)
TOKENS = {
    "ok": (10, 20, 30, 2),
    "keep": (40, 2),
    "parse_failed": (50, 2),
    "length": (60,),
}


class MemoryLedger:
    def __init__(self):
        self.discarded = {}

    def behavior_bundle(self, attempt):
        if attempt != ATTEMPT or attempt in self.discarded:
            raise VersionReportError("ledger attempt is unknown or discarded")
        return BUNDLE

    def discard_attempt(self, attempt, reason):
        self.discarded[attempt] = reason


@dataclass(frozen=True)
class Transition:
    valid_rewards: tuple[float, ...]
    old_value: float
    done: str | None = None
    stepped_tail: bool = False


@dataclass(frozen=True)
class Episode:
    name: str
    reset: str
    status: str
    transitions: tuple[Transition, ...] = ()
    raw_budget: int = 1
    bootstrap: float | None = None


def render(inputs):
    if (
        inputs.prompt_template_id,
        inputs.chat_template_revision,
        inputs.processor_revision,
    ) != ("task-v1", "chat-v2", "processor-v3"):
        raise RecordError("unknown frozen renderer revision")
    return (
        (7,)
        + tuple(
            pixel
            for _identity, frame in inputs.images
            for pixel in bytes.fromhex(frame)
        )
        + (8,)
    )


def planner_scores(inputs, prompt, output):
    if inputs.task != RENDER.task or prompt != EXPANDED:
        raise RecordError("wrong mock planner condition")
    return tuple(None if token == 2 else -token / 10 for token in output)


def updated_planner_scores(inputs, prompt, output):
    return tuple(
        None if score is None else score - 0.5
        for score in planner_scores(inputs, prompt, output)
    )


def executor_scores(marker):
    return (-1 - marker / 10,) + (-2.0,) * 9 + (None,)


def conditioning(marker, observation):
    return {
        "tokenized_prompt": [[marker, 32, 0]],
        "tokenized_prompt_mask": [[True, True, False]],
        "observation_digest": observation,
    }


def make_record(specs, *, unused_choice=False, step=7):
    ledger = MemoryLedger()
    recorder = TrajectoryRecorder(ledger, ATTEMPT, chunk_width=10)
    plans = []
    slots = []
    frozen_transitions = {}
    frozen_values = {}
    marker = 0
    for spec in specs:
        env_id = f"env-{spec.name}"
        if spec.status == "service_failed":
            slots.append(EpisodeSlot(spec.name, env_id, spec.reset, "omni-timeout"))
            continue
        plan_id = scoped_id(ATTEMPT, f"plan-{spec.name}")
        first_goal = Subgoal(
            plan_id,
            f"{spec.name}/first",
            "Lift the cup" if spec.status == "ok" else None,
            min(48, max(1, spec.raw_budget)) if spec.status == "ok" else None,
        )
        goals = (
            (
                first_goal,
                Subgoal(plan_id, f"{spec.name}/second", "Set it on the tray", None),
            )
            if spec.status == "ok"
            else (first_goal,)
        )
        output = TOKENS[spec.status]
        owners = (
            (first_goal.subgoal_id, first_goal.subgoal_id, goals[-1].subgoal_id, None)
            if spec.status == "ok"
            else (first_goal.subgoal_id, None)
            if spec.status == "keep"
            else (None,) * len(output)
        )
        if spec.status == "ok" and spec.raw_budget != first_goal.budget_chunks:
            owners = (owners[0], None, *owners[2:])
        active = set()
        observation = digest((spec.name, "reset"))
        for ordinal, transition in enumerate(spec.transitions):
            marker += 1
            goal = (
                goals[-1]
                if first_goal.budget_chunks is not None
                and ordinal >= first_goal.budget_chunks
                else first_goal
            )
            active.add(goal.subgoal_id)
            count = len(transition.valid_rewards)
            executed = 10 if transition.stepped_tail else count
            terminated = tuple(
                (slot == count - 1 and transition.done == "terminated")
                or (
                    slot == 9
                    and count < 10
                    and transition.stepped_tail
                    and transition.done == "truncated"
                )
                for slot in range(10)
            )
            truncated = tuple(
                (slot == count - 1 and transition.done == "truncated")
                or (
                    slot == 9
                    and count < 10
                    and transition.stepped_tail
                    and transition.done == "terminated"
                )
                for slot in range(10)
            )
            rewards = transition.valid_rewards + (12345.0,) * (10 - count)
            observations = tuple(
                digest((spec.name, ordinal, slot)) for slot in range(executed)
            )
            forward = conditioning(marker, observation)
            observation = observations[count - 1]
            scores = executor_scores(marker)
            trace = ExecutorTrace(
                scoped_id(ATTEMPT, f"executor-{spec.name}-{ordinal}"),
                "omni-1",
                digest(forward),
                "libero-quantiles-v1",
                "flow_sde",
                marker,
                ((0.0, 0.5), (0.5, 0.7), (0.8, 0.9)),
                (1,),
                (0.2, -0.3),
                tuple((slot / 100, 0.5) for slot in range(11)),
                tuple((slot / 50, 1.0) for slot in range(10)),
                11,
                10,
                (True,) * 10 + (False,),
                (scores[0] + 0.01,) + scores[1:],
                transition.old_value + 0.01,
            )
            frozen_transitions[trace.request_id] = (
                trace,
                goal,
                digest(forward),
                ExecutorScores(scores, transition.old_value),
            )
            recorder.record_chunk(
                episode_id=spec.name,
                subgoal=goal,
                rewards=rewards,
                valid_action_count=count,
                flags=StepFlags("pre_fold", terminated, truncated),
                forward_inputs=forward,
                planner_adapter_name=BUNDLE.P,
                executor_version=BUNDLE.E,
                trace=trace,
                executed_action_count=executed,
                observation_slots=observations,
                next_observation_digest=observation,
            )
        bootstrap = None
        if spec.bootstrap is not None:
            goal = (
                goals[-1]
                if first_goal.budget_chunks is not None
                and len(spec.transitions) >= first_goal.budget_chunks
                else first_goal
            )
            forward = conditioning(100 + marker, observation)
            bootstrap = Bootstrap(goal, forward, digest(forward), spec.bootstrap + 0.01)
            frozen_values[bootstrap.input_digest] = (goal, spec.bootstrap)
        slots.append(EpisodeSlot(spec.name, env_id, spec.reset, bootstrap=bootstrap))
        eligible = spec.status in {"ok", "keep"}
        served = tuple(None if token == 2 else -token / 10 + 0.01 for token in output)
        plans.append(
            Plan(
                "golden-run",
                ATTEMPT,
                BUNDLE.bundle_id,
                scoped_id(ATTEMPT, f"planner-{spec.name}"),
                plan_id,
                0,
                spec.name,
                env_id,
                spec.reset,
                BUNDLE.P,
                "vllm-1",
                123,
                RENDER,
                Sampling(),
                EXPANDED,
                output,
                tuple(token if token != 2 else None for token in output),
                served,
                tuple(eligible and owner in active for owner in owners),
                owners,
                "length" if spec.status == "length" else "stop",
                None if spec.status == "length" else 2,
                spec.status,
                goals,
                (spec.raw_budget,) if spec.status == "ok" else (),
                eligible,
                None if eligible else spec.status,
                sum(
                    0.99**index * sum(row.valid_rewards)
                    for index, row in enumerate(spec.transitions)
                ),
                None,
                ((1,),) if spec.status == "ok" else (),
            )
        )

    if plans:
        batch = recorder.seal(
            open_episodes=frozenset(slot.episode_id for slot in slots if slot.bootstrap)
        )
        ends = {episode.episode_id: episode.first_done for episode in batch.episodes}
        plans = [replace(plan, first_done=ends[plan.episode_id]) for plan in plans]
    else:
        batch = SealedBatch(ATTEMPT, BUNDLE.bundle_id, 10, ())
    if unused_choice:
        first = replace(plans[0], sampling=Sampling(n=2))
        unused_id = scoped_id(ATTEMPT, "plan-unused")
        unused_goal = Subgoal(unused_id, "unused", None, None)
        unused = replace(
            first,
            plan_id=unused_id,
            sample_index=1,
            episode_id=None,
            env_id=None,
            output_token_ids=(40, 2),
            scored_token_ids=(40, None),
            behavior_logprobs=(-3.99, None),
            loss_token_mask=(False, False),
            token_owners=("unused", None),
            parse_status="keep",
            subgoals=(unused_goal,),
            raw_budgets=(),
            budget_token_positions=(),
            planner_eligible=False,
            ineligible_reason="unexecuted",
            G=None,
            first_done=None,
        )
        plans = [unused, first, *plans[1:]]

    def executor(trace, goal_id, goal_text, forward):
        saved_trace, goal, expected, scores = frozen_transitions[trace.request_id]
        if (trace, goal_id, goal_text, digest(forward)) != (
            saved_trace,
            goal.subgoal_id,
            goal.subgoal_text,
            expected,
        ):
            raise RecordError(
                "mock executor did not receive saved conditions, actions and trace"
            )
        return scores

    def score_boundary(boundary):
        goal, value = frozen_values[boundary.input_digest]
        if (
            boundary.subgoal != goal
            or digest(boundary.forward_inputs) != boundary.input_digest
        ):
            raise RecordError("wrong frozen bootstrap condition")
        return value

    return (
        A4Record("golden-run", step, batch, tuple(slots), tuple(plans)),
        ledger,
        FrozenScorers(BUNDLE, render, planner_scores, executor, score_boundary),
    )


def grid_case(done, count, *, stepped_tail=True):
    return make_record(
        (
            Episode(
                "grid",
                "reset-grid",
                "ok",
                (
                    Transition(tuple(range(1, 11)), 0.5),
                    Transition(tuple(range(11, 11 + count)), 1.0, done, stepped_tail),
                ),
            ),
        )
    )


def optimizer_case():
    return make_record(
        (
            Episode(
                "ok",
                "reset-A",
                "ok",
                (
                    Transition((1,) + (0,) * 9, 0.5),
                    Transition((2, 0, 0), 1, "terminated", True),
                ),
            ),
            Episode(
                "keep", "reset-A", "keep", (Transition((-1, 0), 0.5, "truncated"),)
            ),
            Episode(
                "parse",
                "reset-A",
                "parse_failed",
                (Transition((0.25,), 0, "terminated"),),
            ),
            Episode(
                "length", "reset-A", "length", (Transition((0.5,), 1, "truncated"),)
            ),
            Episode(
                "open", "reset-B", "ok", (Transition((0,) * 10, 0.75),), bootstrap=0.5
            ),
            Episode("failed", "reset-B", "service_failed"),
            Episode(
                "parse-B",
                "reset-B",
                "parse_failed",
                (Transition((0,), 0, "terminated"),),
            ),
            Episode(
                "length-B", "reset-B", "length", (Transition((0,), 0, "truncated"),)
            ),
        )
    )


def shifted_scores(old):
    planner = {}
    for plan_id, row in old.planner.items():
        ratios = (
            (0.7, 1.5, 1.1, 1) if plan_id.endswith("plan-ok") else (0.5,) * len(row)
        )
        planner[plan_id] = tuple(
            None if score is None else score + log(ratio)
            for score, ratio in zip(row, ratios)
        )
    executor = {}
    for key, scores in old.executor.items():
        ratio, value = {
            ("ok", 0): (1.5, 1.0),
            ("ok", 1): (0.5, 0.75),
            ("keep", 0): (0.5, 0.0),
            ("parse", 0): (1.1, 0.25),
            ("length", 0): (1.5, 1.0),
            ("open", 0): (0.5, 0.5),
        }.get(key, (1.0, 0.0))
        executor[key] = ExecutorScores(
            (scores.logprobs[0] + log(ratio),) + scores.logprobs[1:], value
        )
    return ScoreBatch(planner, executor)


def emit_evidence():
    record, ledger, frozen = grid_case("terminated", 3)
    replay_inputs = []

    def capture_planner(render_inputs, prompt, output):
        replay_inputs.append(digest((asdict(render_inputs), prompt, output)))
        return frozen.planner(render_inputs, prompt, output)

    def capture(trace, goal_id, goal_text, forward):
        replay_inputs.append(digest((goal_id, goal_text, forward, asdict(trace))))
        return frozen.executor(trace, goal_id, goal_text, forward)

    instrumented = replace(frozen, planner=capture_planner, executor=capture)
    before, bootstrap = replay_record(record, ledger, instrumented)
    current_planner = replace(
        frozen, bundle=replace(BUNDLE, P="planner-next"), planner=updated_planner_scores
    )
    (plan,) = record.plans
    live_scores = current_planner.planner(
        plan.render, plan.prompt_token_ids, plan.output_token_ids
    )
    after, _ = replay_record(record, ledger, instrumented)
    print(
        dumps(
            {
                "case": "terminated-k3",
                "record": asdict(record),
                "bootstrap": bootstrap,
                "current_planner_before": BUNDLE.P,
                "current_planner_after": current_planner.bundle.P,
                "current_planner_scores_after": live_scores,
                "frozen_planner_scores": before.planner[plan.plan_id],
                "replay_input_digests_before": replay_inputs[:3],
                "replay_input_digests_after": replay_inputs[3:],
                "frozen_replay_equal": before == after,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    record, ledger, frozen = optimizer_case()
    old, _ = replay_record(record, ledger, frozen)
    update = run_update(record, ledger, frozen, current=shifted_scores(old))
    metric = update.non_keep
    print(
        dumps(
            {
                "case": "positionwise-optimizer",
                "record": asdict(record),
                "planner_optimizer_payload": asdict(update.planner),
                "executor_optimizer_payload": asdict(update.executor),
                "non_keep": {
                    **asdict(metric),
                    "numerator": metric.numerator,
                    "ratio": metric.ratio,
                    "passes_a7": metric.passes_a7,
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    emit_evidence()
