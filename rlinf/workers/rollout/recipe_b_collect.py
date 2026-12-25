"""P0 reset-to-termination collection. Each reset quartet uses four n=1 draws."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Optional, TypeVar, Union

from rlinf.data.schema.recipe_b_record import (
    B_MAX,
    B_MIN,
    A4Record,
    EpisodeSlot,
    Plan,
    RenderInputs,
    Sampling,
    _validate_plan,
    digest,
    finite,
    identity,
    plan_return,
    require,
    scoped_id,
    validate_record,
)
from rlinf.data.schema.recipe_b_recovery import RecoveryLedger
from rlinf.data.schema.recipe_b_requests import Request, RequestJournal
from rlinf.data.schema.recipe_b_trajectory import (
    Attempt,
    BehaviorBundle,
    SealedBatch,
    Subgoal,
    TrajectoryRecorder,
    _prompt_snapshot,
    _require_versions,
)

from .recipe_b_ports import (
    ActionChunk,
    Choice,
    ChunkReceipt,
    Delivery,
    Endpoint,
    Environment,
    ExecutorInput,
    PlannerInput,
    ResetSlot,
    Services,
)

WIDTH = 10
Payload = TypeVar("Payload", PlannerInput, ExecutorInput)
Result = TypeVar("Result")


class AttemptLost(RuntimeError):
    """The old attempt cannot be completed with known request/action identities."""


@dataclass(frozen=True)
class _PendingChunk:
    ordinal: int
    actions: tuple[tuple[float, ...], ...]
    before_step: Callable[[int], None]
    pending: list[tuple[Attempt, str, int, int]]


@dataclass(frozen=True)
class _ExecutorRequest:
    label: str
    payload: ExecutorInput


def _check_instance(endpoint, instance):
    if endpoint.instance_id != instance:
        raise AttemptLost("response identity or server instance changed")


def sample_many(
    endpoint: Endpoint[Payload, Result],
    journal: RequestJournal,
    payloads: Mapping[str, Payload],
    *,
    allow_transport_resend: bool = True,
    on_request: Callable[[dict], None] | None = None,
) -> dict[str, tuple[Request, Result | None]]:
    if not payloads:
        return {}
    instance = endpoint.instance_id
    bodies = {label: asdict(payload) for label, payload in payloads.items()}
    requests = {
        label: journal.submit(scoped_id(journal.attempt, label), instance, body)
        for label, body in bodies.items()
    }
    submissions = tuple(
        (requests[label], payload) for label, payload in payloads.items()
    )
    _check_instance(endpoint, instance)
    if on_request is not None:
        on_request(
            {
                "event": "submit",
                "requests": [asdict(request) for request, _ in submissions],
            }
        )
    try:
        replies = dict(endpoint.submit_many(submissions))
    except TimeoutError:
        replies = {}
    if on_request is not None:
        on_request(
            {
                "event": "submit_replies",
                "replies": [
                    {
                        "key": key,
                        "request": asdict(reply.request),
                        "status": reply.status,
                    }
                    for key, reply in replies.items()
                ],
            }
        )
    _check_instance(endpoint, instance)
    by_id = {request.request_id: request for request in requests.values()}
    if any(by_id.get(key) != reply.request for key, reply in replies.items()):
        raise AttemptLost("response identity or server instance changed")

    return {
        label: (
            request,
            _accept_sample(
                endpoint,
                journal,
                request,
                payloads[label],
                bodies[label],
                replies.get(request.request_id),
                allow_transport_resend=allow_transport_resend,
                on_request=on_request,
            ),
        )
        for label, request in requests.items()
    }


def _accept_sample(
    endpoint: Endpoint[Payload, Result],
    journal: RequestJournal,
    request: Request,
    payload: Payload,
    body: dict,
    response: Delivery[Result] | None,
    *,
    allow_transport_resend: bool,
    on_request: Callable[[dict], None] | None,
) -> Result | None:
    instance = request.server_instance_id

    def deliver(event, operation, *args):
        _check_instance(endpoint, instance)
        try:
            result = operation(request, *args)
        except TimeoutError:
            result = None
        except AttemptLost as error:
            if on_request is not None:
                on_request(
                    {
                        "event": event,
                        "request": asdict(request),
                        "status": "rejected",
                        "reason": str(error),
                    }
                )
            raise
        if on_request is not None:
            on_request(
                {
                    "event": event,
                    "request": asdict(request),
                    "status": None if result is None else result.status,
                    "reply": None if result is None else asdict(result.request),
                }
            )
        _check_instance(endpoint, instance)
        if result is not None and result.request != request:
            raise AttemptLost("response identity or server instance changed")
        return result

    if response is None or response.status == "pending":
        journal.query(request.request_id, instance)
        response = deliver("query", endpoint.query)
    if (
        (response is None or response.status == "pending")
        and allow_transport_resend
        and endpoint.deduplicates
    ):
        journal.transport_retry(request.request_id, instance, body)
        response = deliver("resend", endpoint.resend, payload)
    if response is None or response.status in {"unknown", "pending", "expired"}:
        journal.expire(request.request_id, instance)
        raise AttemptLost("sampling result unavailable on original request")
    if response.status == "failed":
        require(response.value is None, "failed response contains a sample")
        return None
    require(
        response.status == "completed" and response.value is not None,
        "invalid response",
    )
    journal.complete(request.request_id, instance, asdict(response.value))
    choice_index = (
        response.value.sample_index if isinstance(response.value, Choice) else 0
    )
    journal.accept_choice(request.request_id, instance, choice_index)
    return deepcopy(response.value)


def _plan(run_id, bundle, request, inputs, choice, slot) -> Plan:
    require(choice.version == bundle.P, "wrong planner version before execution")
    plan_id = f"{request.request_id}/choice-{choice.sample_index}"
    if choice.parse_status == "ok":
        budgets = tuple(min(B_MAX, max(B_MIN, raw)) for raw in choice.raw_budgets) + (
            None,
        )
        require(len(choice.texts) == len(budgets), "typed choice schedule mismatch")
        goals = tuple(
            Subgoal(plan_id, f"{plan_id}/stage-{index}", text, budget)
            for index, (text, budget) in enumerate(zip(choice.texts, budgets))
        )
    else:
        require(not choice.texts, "task-only choice supplied stage text")
        goals = (Subgoal(plan_id, f"{plan_id}/stage-0", None, None),)
    require(
        all(
            stage is None or (type(stage) is int and 0 <= stage < len(goals))
            for stage in choice.token_stages
        ),
        "invalid typed token stage",
    )
    owners = [
        None if stage is None else goals[stage].subgoal_id
        for stage in choice.token_stages
    ]
    for goal, raw, positions in zip(
        goals, choice.raw_budgets, choice.budget_token_positions
    ):
        for index in positions:
            require(
                type(index) is int and 0 <= index < len(owners),
                "invalid budget token index",
            )
            owners[index] = goal.subgoal_id if raw == goal.budget_chunks else None
    plan = Plan(
        run_id,
        request.attempt,
        bundle.bundle_id,
        request.request_id,
        plan_id,
        choice.sample_index,
        None,
        None,
        slot.reset_state_id,
        choice.version,
        request.server_instance_id,
        inputs.seed,
        inputs.render,
        inputs.sampling,
        inputs.prompt_token_ids,
        choice.output_token_ids,
        choice.scored_token_ids,
        choice.behavior_logprobs,
        (False,) * len(owners),
        tuple(owners),
        choice.finish_reason,
        choice.stop_reason,
        choice.parse_status,
        goals,
        choice.raw_budgets,
        False,
        "unexecuted",
        None,
        None,
        choice.budget_token_positions,
    )
    _validate_plan(plan, None)
    return plan


_Rollout = Generator[
    Union[_ExecutorRequest, _PendingChunk],
    Union[tuple[Request, Optional[ActionChunk]], ChunkReceipt],
    None,
]


def _rollout(
    ledger,
    recorder,
    journal,
    slot,
    plan,
    episode_id,
    observation,
    bundle,
    max_chunks,
    condition,
) -> _Rollout:
    stage = stage_clock = 0
    for ordinal in range(max_chunks):
        goal = plan.subgoals[stage]
        forward = _prompt_snapshot(condition(plan.render.task, observation, goal))
        forward["observation_digest"] = digest(observation)
        seed = int(digest((slot.seed, "executor", ordinal))[:8], 16)
        sampled = yield _ExecutorRequest(
            f"{episode_id}/chunk-{ordinal}",
            ExecutorInput(bundle.E, goal, forward, seed),
        )
        assert isinstance(sampled, tuple)
        request, result = sampled
        if result is None:
            raise AttemptLost("executor refused a scheduled chunk")
        _require_versions(bundle, plan.planner_adapter_name, result.version)
        ledger.behavior_bundle(journal.attempt)
        trace = result.trace
        require(
            (trace.request_id, trace.server_instance_id, trace.input_digest, trace.seed)
            == (request.request_id, request.server_instance_id, digest(forward), seed),
            "executor trace is not bound to original request and conditioning",
        )
        pending = []

        def before_step(action_slot):
            require(action_slot == len(pending) < WIDTH, "out-of-order physical action")
            pending.append(
                journal.dispatch_action(
                    journal.attempt, episode_id, ordinal, action_slot
                )
            )

        require(
            len(trace.env_actions) == WIDTH
            and trace.env_horizon == WIDTH
            and all(
                len(action) == 7 and all(map(finite, action))
                for action in trace.env_actions
            ),
            "invalid LIBERO action chunk",
        )
        require(
            trace.sampler == "flow_sde"
            and len(trace.chains) == 6
            and len(trace.denoise_inds) == 1,
            "expected five-step flow-SDE training trace",
        )
        receipt = yield _PendingChunk(ordinal, trace.env_actions, before_step, pending)
        assert isinstance(receipt, ChunkReceipt)
        valid, executed = receipt.valid_action_count, receipt.executed_action_count
        flags = receipt.flags
        require(
            len(receipt.successes)
            == len(flags.terminated)
            == len(flags.truncated)
            == WIDTH
            and all(type(bit) is bool for bit in receipt.successes)
            and not any(receipt.successes[executed:]),
            "invalid per-action success evidence",
        )
        terminal = flags.terminated[valid - 1] or flags.truncated[valid - 1]
        require(
            not any(receipt.successes[: valid - int(terminal)]),
            "success before first done",
        )
        raw_rewards = tuple(int(success) for success in receipt.successes)
        slots = tuple(digest(obs) for obs in receipt.observations)
        observation = receipt.observations[valid - 1]
        recorder.record_chunk(
            episode_id=episode_id,
            subgoal=goal,
            rewards=raw_rewards,
            valid_action_count=valid,
            flags=flags,
            forward_inputs=forward,
            planner_adapter_name=plan.planner_adapter_name,
            executor_version=result.version,
            trace=trace,
            executed_action_count=executed,
            observation_slots=slots,
            next_observation_digest=digest(observation),
        )
        if terminal:
            return
        stage_clock += 1
        if stage_clock == goal.budget_chunks:
            stage += 1
            stage_clock = 0
    raise AttemptLost("environment horizon ended without a first-done receipt")


def _drive_wave(
    ledger: RecoveryLedger,
    environment: Environment,
    executor: Endpoint[ExecutorInput, ActionChunk],
    journal: RequestJournal,
    rollouts: Mapping[str, _Rollout],
    *,
    allow_transport_resend: bool,
    on_request: Callable[[dict], None] | None,
) -> None:
    queued = {episode: next(rollout) for episode, rollout in rollouts.items()}
    while queued:
        payloads, labels = {}, {}
        for episode, inference in queued.items():
            assert isinstance(inference, _ExecutorRequest)
            payloads[inference.label] = inference.payload
            labels[episode] = inference.label
        sampled = sample_many(
            executor,
            journal,
            payloads,
            allow_transport_resend=allow_transport_resend,
            on_request=on_request,
        )
        ready = {}
        for episode, label in labels.items():
            dispatch = rollouts[episode].send(sampled[label])
            assert isinstance(dispatch, _PendingChunk)
            ready[episode] = dispatch
        intent = ledger.reserve_action_batch(
            journal.attempt,
            WIDTH,
            {episode: dispatch.ordinal for episode, dispatch in ready.items()},
        )

        def before_step(episode, action_slot):
            ledger.require_action_admission(journal.attempt, intent)
            ready[episode].before_step(action_slot)

        try:
            receipts = environment.step_chunks(
                {episode: dispatch.actions for episode, dispatch in ready.items()},
                before_step,
            )
            require(receipts.keys() == ready.keys(), "missing or extra episode receipt")
            for episode, dispatch in ready.items():
                receipt = receipts[episode]
                valid, executed = (
                    receipt.valid_action_count,
                    receipt.executed_action_count,
                )
                require(
                    type(valid) is type(executed) is int
                    and 1
                    <= valid
                    <= executed
                    == len(receipt.observations)
                    == len(dispatch.pending)
                    <= WIDTH,
                    "physical action count disagrees with dispatches",
                )
            ledger.confirm_action_batch(
                journal.attempt,
                intent,
                {
                    episode: receipt.executed_action_count
                    for episode, receipt in receipts.items()
                },
            )
            for dispatch in ready.values():
                for key in dispatch.pending:
                    journal.acknowledge_action(key)
        except Exception as error:
            for episode, dispatch in ready.items():
                if dispatch.pending:
                    journal.lose_episode(episode)
            if isinstance(error, TimeoutError):
                raise AttemptLost("ambiguous environment action ACK") from error
            raise
        next_round = {}
        for episode in ready:
            try:
                next_round[episode] = rollouts[episode].send(receipts[episode])
            except StopIteration:
                continue
        queued = next_round


def collect(
    ledger: RecoveryLedger,
    journal: RequestJournal,
    environment: Environment,
    services: Services,
    *,
    run_id: str,
    step: int,
    slots: tuple[ResetSlot, ...],
    max_chunks: int,
    render_prompt: Callable[[RenderInputs], tuple[int, ...]] | None = None,
    condition_prompt: Callable[[str, object, Subgoal], Mapping[str, object]]
    | None = None,
    allow_transport_resend: bool = True,
    on_request: Callable[[dict], None] | None = None,
) -> tuple[A4Record, BehaviorBundle | None]:
    attempt = journal.attempt
    bundle = ledger.behavior_bundle(attempt)
    render = services.render if render_prompt is None else render_prompt
    condition = services.condition if condition_prompt is None else condition_prompt

    def observe(role):
        if on_request is None:
            return None
        return lambda event: on_request({"role": role, **event})

    planner_observer = observe("planner")
    executor_observer = observe("executor")
    require(
        bool(slots)
        and all(
            identity(slot.env_id)
            and identity(slot.reset_state_id)
            and type(slot.seed) is int
            and slot.seed >= 0
            for slot in slots
        )
        and all(
            count == 4
            for count in Counter(slot.reset_state_id for slot in slots).values()
        ),
        "P0 reset schedule requires quartets",
    )
    require(
        len({(slot.reset_state_id, slot.seed) for slot in slots}) == len(slots),
        "reset quartet needs distinct draw seeds",
    )
    recorder = TrajectoryRecorder(ledger, attempt, chunk_width=WIDTH)
    scheduled, plans, reset_inputs = [], {}, {}
    wave_size = environment.wave_size
    require(type(wave_size) is int and wave_size > 0, "invalid environment wave size")
    for start in range(0, len(slots), wave_size):
        rollouts = {}
        requests = {
            scoped_id(attempt, f"episode-{index}"): slot
            for index, slot in enumerate(slots[start : start + wave_size], start)
        }
        resets = environment.reset_wave(requests)
        require(resets.keys() == requests.keys(), "missing or foreign reset receipt")
        reset_plans = {}
        planner_inputs = {}
        for index, (episode_id, slot) in enumerate(requests.items(), start):
            reset = resets[episode_id]
            require(not reset.render.history, "P0 expects reset render without history")
            reset_identity = digest((asdict(reset.render), reset.observation))
            require(
                reset_inputs.setdefault(slot.reset_state_id, reset_identity)
                == reset_identity,
                "reset quartet does not share initial conditions",
            )
            label = f"plan-{index}"
            reset_plans[episode_id] = label
            planner_inputs[label] = PlannerInput(
                bundle.P, reset.render, render(reset.render), Sampling(), slot.seed
            )
        sampled = sample_many(
            services.planner,
            journal,
            planner_inputs,
            allow_transport_resend=allow_transport_resend,
            on_request=planner_observer,
        )
        for episode_id, label in reset_plans.items():
            slot = requests[episode_id]
            request, choice = sampled[label]
            if choice is None:
                scheduled.append(
                    EpisodeSlot(
                        episode_id, slot.env_id, slot.reset_state_id, "planner failed"
                    )
                )
                continue
            plan = _plan(run_id, bundle, request, planner_inputs[label], choice, slot)
            rollouts[episode_id] = _rollout(
                ledger,
                recorder,
                journal,
                slot,
                plan,
                episode_id,
                resets[episode_id].observation,
                bundle,
                max_chunks,
                condition,
            )
            scheduled.append(EpisodeSlot(episode_id, slot.env_id, slot.reset_state_id))
            plans[episode_id] = replace(plan, episode_id=episode_id, env_id=slot.env_id)
        _drive_wave(
            ledger,
            environment,
            services.executor,
            journal,
            rollouts,
            allow_transport_resend=allow_transport_resend,
            on_request=executor_observer,
        )
    batch = (
        recorder.seal() if plans else SealedBatch(attempt, bundle.bundle_id, WIDTH, ())
    )
    for episode in batch.episodes:
        plan = plans[episode.episode_id]
        active = {segment.subgoal.subgoal_id for segment in episode.segments}
        eligible = plan.parse_status in {"ok", "keep"}
        plans[episode.episode_id] = replace(
            plan,
            planner_eligible=eligible,
            ineligible_reason=None if eligible else plan.parse_status,
            G=plan_return(episode),
            first_done=episode.first_done,
            loss_token_mask=tuple(
                eligible and owner in active for owner in plan.token_owners
            ),
        )
    record = A4Record(run_id, step, batch, tuple(scheduled), tuple(plans.values()))
    validate_record(record, ledger, render_prompt=render)
    observed = None
    if batch.episodes:
        observed = BehaviorBundle(
            bundle.bundle_id,
            record.plans[0].planner_adapter_name,
            batch.episodes[0].chunks[0].executor_version,
        )
    return record, observed
