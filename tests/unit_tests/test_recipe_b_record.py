"""Experiment 1 admissible records, one-field mutations, and retry identities."""

from dataclasses import replace

import pytest

from recipe_b_golden import (
    ATTEMPT,
    BUNDLE,
    EXPANDED,
    Episode,
    Transition,
    grid_case,
    make_record,
    optimizer_case,
    render,
    updated_planner_scores,
)
from rlinf.data.schema.recipe_b_record import (
    _validate_plan,
    _validate_trace,
    digest,
    execution_mask,
    scoped_id,
    validate_record as validate_a4,
)
from rlinf.data.schema.recipe_b_requests import RequestJournal
from rlinf.data.schema.recipe_b_trajectory import (
    Attempt,
    FirstDone,
    RecordError,
    VersionReportError,
)
from rlinf.data.schema.recipe_b_update import replay_record


def validate_record(record, ledger):
    validate_a4(record, ledger, render_prompt=render)


@pytest.mark.parametrize("value", [float("nan"), object()])
def test_digest_rejects_invalid_saved_inputs(value):
    with pytest.raises(
        RecordError, match="expected finite JSON-compatible saved inputs"
    ):
        digest({"value": value})


@pytest.mark.parametrize(
    "changes, reason",
    [
        (dict(request_id="unscoped"), "executor request scope"),
        (dict(normalization_id=""), "executor source identity"),
        (dict(seed=-1), "executor sampler or seed"),
        (dict(env_horizon=9), "executor horizons"),
        (dict(model_actions=((0,),)), "executor action shape or value"),
        (dict(behavior_logprobs=(None,) * 11), "invalid executor logprob"),
    ],
)
def test_executor_trace_schema_rejects_corruption(changes, reason):
    record, _, _ = grid_case("terminated", 1)
    chunk = record.batch.episodes[0].chunks[-1]
    with pytest.raises(RecordError, match=reason):
        _validate_trace(replace(chunk, trace=replace(chunk.trace, **changes)), 10)


def test_raw_reward_slots_must_be_present():
    record, _, _ = grid_case("terminated", 1)
    chunk = record.batch.episodes[0].chunks[-1]
    with pytest.raises(RecordError, match="missing raw reward slots"):
        _validate_trace(replace(chunk, raw_rewards=None), 10)


def test_cannot_report_done_in_an_unexecuted_slot():
    record, _, _ = grid_case("terminated", 1)
    chunk = record.batch.episodes[0].chunks[-1]
    flags = replace(chunk.flags, truncated=(False,) * 9 + (True,))
    with pytest.raises(RecordError, match="done in unexecuted slot"):
        _validate_trace(
            replace(
                chunk,
                executed_action_count=1,
                observation_slots=chunk.observation_slots[:1],
                flags=flags,
            ),
            10,
        )


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda plan: replace(plan, sample_index=-1), "invalid choice index"),
        (lambda plan: replace(plan, seed=-1), "planner seed or instance"),
        (
            lambda plan: replace(plan, render=replace(plan.render, task=" ")),
            "invalid reset render inputs",
        ),
        (
            lambda plan: replace(
                plan, render=replace(plan.render, images=(("digest", "xx"),))
            ),
            "invalid image bytes",
        ),
        (
            lambda plan: replace(
                plan,
                render=replace(
                    plan.render, images=(("bad-digest", plan.render.images[0][1]),)
                ),
            ),
            "image reference digest mismatch",
        ),
        (
            lambda plan: replace(plan, prompt_token_ids=(-1,)),
            "invalid planner token IDs",
        ),
        (lambda plan: replace(plan, finish_reason="abort"), "plan finish/parse status"),
        (lambda plan: replace(plan, stop_reason=-1), "invalid stop reason"),
        (
            lambda plan: replace(
                plan,
                subgoals=(replace(plan.subgoals[0], plan_id="other"),)
                + plan.subgoals[1:],
            ),
            "invalid parsed subgoal identities",
        ),
        (
            lambda plan: replace(plan, ineligible_reason="parse_failed"),
            "planner eligibility mismatch",
        ),
        (
            lambda plan: replace(plan, budget_token_positions=()),
            "missing budget token positions",
        ),
        (
            lambda plan: replace(plan, budget_token_positions=((),)),
            "missing budget token positions",
        ),
        (
            lambda plan: replace(plan, budget_token_positions=((99,),)),
            "invalid budget token position",
        ),
        (
            lambda plan: replace(
                plan, token_owners=("unknown",) + plan.token_owners[1:]
            ),
            "unknown loss token owner",
        ),
        (
            lambda plan: replace(plan, stop_reason=plan.output_token_ids[0]),
            "control stop token has loss owner",
        ),
        (
            lambda plan: replace(
                plan,
                token_owners=(None,) * 4,
                loss_token_mask=(False,) * 4,
                raw_budgets=(0,),
                subgoals=(replace(plan.subgoals[0], budget_chunks=1), plan.subgoals[1]),
            ),
            "eligible plan has no loss tokens",
        ),
    ],
)
def test_saved_planner_choice_schema(change, reason):
    record, _, _ = grid_case("terminated", 1)
    with pytest.raises(RecordError, match=reason):
        _validate_plan(change(record.plans[0]), record.batch.episodes[0])


def test_unselected_choice_rejects_trajectory_fields_and_fallback_budget():
    record, _, _ = make_record(
        (Episode("done", "reset", "ok", (Transition((1,), 0, "terminated"),)),),
        unused_choice=True,
    )
    unused = next(plan for plan in record.plans if plan.episode_id is None)
    with pytest.raises(RecordError, match="unexecuted choice has trajectory fields"):
        _validate_plan(replace(unused, G=0), None)
    with pytest.raises(RecordError, match="task-only fallback schedule"):
        _validate_plan(replace(unused, raw_budgets=(1,)), None)


def test_plan_rejects_swapped_execution_schedule():
    record, _, _ = grid_case("terminated", 1)
    episode = record.batch.episodes[0]
    wrong = replace(
        episode,
        chunks=(
            replace(episode.chunks[0], subgoal=episode.chunks[1].subgoal),
            episode.chunks[1],
        ),
    )
    with pytest.raises(RecordError, match="executed subgoal schedule mismatch"):
        _validate_plan(record.plans[0], wrong)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda record: replace(record, step=-1), "invalid run or step"),
        (
            lambda record: replace(
                record, batch=replace(record.batch, attempt=Attempt(-1, 1))
            ),
            "invalid attempt identity",
        ),
        (lambda record: replace(record, slots=()), "invalid P0 slots or chunk width"),
        (
            lambda record: replace(
                record, slots=(replace(record.slots[0], env_id=""),)
            ),
            "invalid scheduled slot identity",
        ),
        (
            lambda record: replace(
                record, slots=(replace(record.slots[0], service_failure=""),)
            ),
            "invalid service failure slot",
        ),
        (
            lambda record: replace(
                record, slots=(replace(record.slots[0], service_failure="timeout"),)
            ),
            "scheduled episodes missing or misclassified",
        ),
        (
            lambda record: replace(
                record, plans=(replace(record.plans[0], run_id="other"),)
            ),
            "plan mixes run, bundle or attempt",
        ),
        (
            lambda record: replace(
                record, plans=(replace(record.plans[0], request_id="other"),)
            ),
            "planner request or plan scope",
        ),
        (
            lambda record: replace(
                record, plans=(replace(record.plans[0], env_id="other"),)
            ),
            "plan slot identity mismatch",
        ),
        (
            lambda record: replace(record, plans=()),
            "executed episode missing its reset plan",
        ),
    ],
)
def test_a4_record_rejects_inconsistent_links(change, reason):
    record, ledger, _ = grid_case("terminated", 1)
    with pytest.raises(RecordError, match=reason):
        validate_record(change(record), ledger)


def test_same_request_cannot_claim_different_seed_independent_render():
    record, ledger, _ = make_record(
        (Episode("done", "reset", "ok", (Transition((1,), 0, "terminated"),)),),
        unused_choice=True,
    )
    with pytest.raises(RecordError, match="request choices disagree on shared fields"):
        validate_record(
            replace(
                record,
                plans=(
                    record.plans[0],
                    replace(record.plans[1], server_instance_id="elsewhere"),
                ),
            ),
            ledger,
        )


def test_bad_planner_version_fences_attempt():
    record, ledger, _ = grid_case("terminated", 1)
    invalid = replace(
        record, plans=(replace(record.plans[0], planner_adapter_name="other"),)
    )
    with pytest.raises(VersionReportError):
        validate_record(invalid, ledger)
    assert record.batch.attempt in ledger.discarded


def test_open_bootstrap_is_bound_to_last_observation():
    record, ledger, _ = make_record(
        (Episode("open", "reset", "ok", (Transition((0,) * 10, 0),), bootstrap=0.2),)
    )
    slot = record.slots[0]
    with pytest.raises(RecordError, match="wrong open-boundary bootstrap"):
        validate_record(
            replace(
                record,
                slots=(
                    replace(
                        slot, bootstrap=replace(slot.bootstrap, input_digest="other")
                    ),
                ),
            ),
            ledger,
        )


def test_executor_conditioning_must_join_previous_observation():
    record, ledger, _ = grid_case("terminated", 1)
    episode = record.batch.episodes[0]
    first, second = episode.chunks
    inputs = {**second.forward_inputs, "observation_digest": "other"}
    second = replace(
        second,
        forward_inputs=inputs,
        trace=replace(second.trace, input_digest=digest(inputs)),
    )
    invalid = replace(
        record,
        batch=replace(
            record.batch, episodes=(replace(episode, chunks=(first, second)),)
        ),
    )
    with pytest.raises(RecordError, match="chunk observation chain mismatch"):
        validate_record(invalid, ledger)


@pytest.mark.parametrize("done", ["terminated", "truncated"])
@pytest.mark.parametrize("count", range(1, 11))
def test_two_segment_first_done_grid(done, count):
    record, ledger, frozen = grid_case(done, count)
    (episode,) = record.batch.episodes
    (plan,) = record.plans
    first, second = episode.chunks
    assert (
        episode.first_done
        == plan.first_done
        == FirstDone(9 + count, done == "terminated", done == "truncated")
    )
    assert sum(chunk.valid_action_count for chunk in episode.chunks) == 10 + count
    assert [segment.chunk_range for segment in episode.segments] == [(0, 1), (1, 2)]
    assert [segment.env_step_range for segment in episode.segments] == [
        (0, 10),
        (10, 10 + count),
    ]
    assert episode.segments[0].rewards == tuple(range(1, 11))
    assert episode.segments[1].rewards == tuple(range(11, 11 + count))
    assert first.rewards == tuple(range(1, 11))
    assert second.raw_rewards[count:] == (12345.0,) * (10 - count)
    assert second.executed_action_count == 10
    assert second.rewards[count:] == (0,) * (10 - count)
    assert second.next_observation_digest == second.observation_slots[count - 1]
    assert execution_mask(second) == (True,) * count + (False,) * (10 - count)
    assert plan.G == pytest.approx(
        (65.89, 77.77, 90.64, 104.50, 119.35, 135.19, 152.02, 169.84, 188.65, 208.45)[
            count - 1
        ]
    )
    assert plan.prompt_token_ids == EXPANDED
    assert plan.behavior_logprobs == (-0.99, -1.99, -2.99, None)
    old, bootstrap = replay_record(record, ledger, frozen)
    assert bootstrap == {"grid": 0.0}
    assert old.planner[plan.plan_id] == (-1.0, -2.0, -3.0, None)
    assert old.executor["grid", 1].logprobs == (-1.2,) + (-2.0,) * 9 + (None,)


def test_boundary_rolls_to_next_segment_after_full_budget():
    record, ledger, frozen = grid_case("terminated", 1)
    validate_record(record, ledger)
    first, second = record.batch.episodes[0].segments
    assert first.subgoal.budget_chunks == 1
    assert second.subgoal.budget_chunks is None
    assert second.chunk_range == (1, 2)
    assert replay_record(record, ledger, frozen)[1] == {"grid": 0.0}


def test_boundary_unreached_segment_and_upper_clamp():
    record, ledger, frozen = make_record(
        (
            Episode(
                "early",
                "reset",
                "ok",
                (Transition((3, 4), 0.25, "terminated"),),
                raw_budget=90,
            ),
        )
    )
    validate_record(record, ledger)
    (plan,) = record.plans
    assert [goal.budget_chunks for goal in plan.subgoals] == [48, None]
    assert len(record.batch.episodes[0].segments) == 1
    assert plan.loss_token_mask == (True, False, False, False)
    invalid = replace(
        plan, token_owners=(plan.subgoals[0].subgoal_id,) * 2 + plan.token_owners[2:]
    )
    with pytest.raises(RecordError, match="clamped budget token"):
        validate_record(replace(record, plans=(invalid,)), ledger)
    assert plan.G == 7
    assert replay_record(record, ledger, frozen)[1] == {"early": 0.0}


def test_boundary_reordered_batch_joins_by_id():
    record, ledger, frozen = optimizer_case()
    reordered = replace(
        record,
        slots=record.slots[::-1],
        plans=record.plans[::-1],
        batch=replace(record.batch, episodes=record.batch.episodes[::-1]),
    )
    assert replay_record(reordered, ledger, frozen) == replay_record(
        record, ledger, frozen
    )


def test_boundary_shared_request_unexecuted_choice():
    record, ledger, frozen = make_record(
        (Episode("one", "reset", "keep", (Transition((1,), 0.0, "terminated"),)),),
        unused_choice=True,
    )
    unused, used = record.plans
    assert unused.request_id == used.request_id
    assert (unused.sample_index, used.sample_index) == (1, 0)
    assert unused.plan_id != used.plan_id
    assert unused.G is unused.first_done is unused.episode_id is unused.env_id is None
    assert unused.loss_token_mask == (False, False)
    assert replay_record(record, ledger, frozen)[1] == {"one": 0.0}


def test_boundary_no_physical_tail_and_probability_crop():
    record, ledger, frozen = grid_case("truncated", 2, stepped_tail=False)
    chunk = record.batch.episodes[0].chunks[-1]
    assert chunk.executed_action_count == 2
    assert len(chunk.trace.model_actions) == 11
    assert len(chunk.trace.env_actions) == 10
    assert chunk.trace.logprob_mask == (True,) * 10 + (False,)
    assert execution_mask(chunk) == (True, True) + (False,) * 8
    replay_record(record, ledger, frozen)


def test_lower_budget_clamp_keeps_switch_and_masks_clamped_digit():
    record, ledger, frozen = make_record(
        (
            Episode(
                "lower",
                "reset",
                "ok",
                (
                    Transition((0,) * 10, 0),
                    Transition((1,), 0, "terminated"),
                ),
                raw_budget=0,
            ),
        )
    )
    (plan,) = record.plans
    assert plan.subgoals[0].budget_chunks == 1
    assert (
        tuple(chunk.subgoal for chunk in record.batch.episodes[0].chunks)
        == plan.subgoals
    )
    assert plan.loss_token_mask == (True, False, True, False)
    replay_record(record, ledger, frozen)


def test_boundary_open_bootstrap_at_subgoal_switch():
    record, ledger, frozen = make_record(
        (Episode("open", "reset", "ok", (Transition((0,) * 10, 0.75),), bootstrap=0.5),)
    )
    assert record.slots[0].bootstrap.subgoal == record.plans[0].subgoals[1]
    assert record.plans[0].loss_token_mask == (True, True, False, False)
    assert replay_record(record, ledger, frozen)[1] == {"open": 0.5}


def test_replay_uses_frozen_scorer_and_byte_identical_conditioning_after_planner_update():
    record, ledger, frozen = grid_case("terminated", 3)
    observed = []

    def replay_executor(trace, goal_id, goal_text, forward):
        observed.append(
            (goal_id, goal_text, digest(forward), trace.noise, trace.denoise_inds)
        )
        return frozen.executor(trace, goal_id, goal_text, forward)

    instrumented = replace(frozen, executor=replay_executor)
    before = replay_record(record, ledger, instrumented)
    current = replace(
        frozen, bundle=replace(BUNDLE, P="planner-next"), planner=updated_planner_scores
    )
    (plan,) = record.plans
    assert current.planner(
        plan.render, plan.prompt_token_ids, plan.output_token_ids
    ) == (-1.5, -2.5, -3.5, None)
    after = replay_record(record, ledger, instrumented)
    assert before == after
    assert (
        observed[:2]
        == observed[2:]
        == [
            (
                chunk.subgoal.subgoal_id,
                chunk.subgoal.subgoal_text,
                chunk.trace.input_digest,
                (0.2, -0.3),
                (1,),
            )
            for chunk in record.batch.episodes[0].chunks
        ]
    )
    with pytest.raises(RecordError, match="wrong frozen scorer bundle"):
        replay_record(record, ledger, current)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("tail_reward", "nonzero reward"),
        ("wrong_done", "raw first-done slot"),
        ("first_done_pair", "first-done index or flag pair"),
        ("wrong_range", "env-step endpoints"),
        ("replanned_subgoal", "subgoal join"),
        ("prompt_mask", "changed executor conditioning"),
        ("ragged_prompt", "prompt mask shape"),
        ("raw_reward", "reward differs"),
        ("tail_observation", "observation slot"),
        ("physical_count", "physical execution count"),
        ("executor_version", "executor version report"),
        ("missing_executor_version", "missing executor version"),
        ("mixed_generation", "mixes a behavior bundle or attempt"),
        ("mixed_bundle", "mixes a behavior bundle or attempt"),
        ("wrong_logprob_crop", "logprob crop mask"),
        ("missing_trace", "missing executor trace"),
        ("invalid_noise", "denoising trace"),
        ("invalid_value", "invalid executor old value"),
        ("duplicate_executor_response", "duplicate request response"),
    ],
)
def test_rejects_chunk_mutation(field, message):
    record, ledger, _ = grid_case("terminated", 3)
    (episode,) = record.batch.episodes
    first, last = episode.chunks
    trace = last.trace
    episode_mutation = {
        "first_done_pair": dict(first_done=FirstDone(12, False, True)),
        "wrong_range": dict(
            segments=(
                episode.segments[0],
                replace(episode.segments[1], env_step_range=(9, 13)),
            )
        ),
    }
    chunk_mutation = {
        "tail_reward": dict(rewards=last.raw_rewards),
        "wrong_done": dict(valid_action_count=4, rewards=last.rewards),
        "replanned_subgoal": dict(
            subgoal=replace(last.subgoal, subgoal_text="new plan")
        ),
        "prompt_mask": dict(
            forward_inputs=dict(
                last.forward_inputs, tokenized_prompt_mask=[[True, False, True]]
            )
        ),
        "ragged_prompt": dict(
            forward_inputs=dict(
                last.forward_inputs,
                tokenized_prompt=[[2], [1, 2]],
                tokenized_prompt_mask=[[True], [True, False]],
            )
        ),
        "raw_reward": dict(raw_rewards=(199,) + last.raw_rewards[1:]),
        "tail_observation": dict(next_observation_digest=last.observation_slots[-1]),
        "physical_count": dict(executed_action_count=2),
        "executor_version": dict(executor_version="executor-new"),
        "missing_executor_version": dict(executor_version=None),
        "mixed_generation": dict(attempt=Attempt(4, 25)),
        "mixed_bundle": dict(bundle_id="N+1"),
        "wrong_logprob_crop": dict(
            trace=replace(trace, logprob_mask=execution_mask(last) + (False,))
        ),
        "missing_trace": dict(trace=None),
        "invalid_noise": dict(trace=replace(trace, noise=(float("nan"), 0.5))),
        "invalid_value": dict(trace=replace(trace, old_value=float("nan"))),
        "duplicate_executor_response": dict(
            trace=replace(trace, request_id=first.trace.request_id)
        ),
    }
    if field in episode_mutation:
        invalid = replace(episode, **episode_mutation[field])
    else:
        invalid = replace(
            episode, chunks=(first, replace(last, **chunk_mutation[field]))
        )
    with pytest.raises(RecordError, match=message):
        validate_record(
            replace(record, batch=replace(record.batch, episodes=(invalid,))), ledger
        )
    assert bool(ledger.discarded) == (
        field in {"executor_version", "missing_executor_version"}
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"scored_token_ids": (20, 10, 30, None)}, "misaligned chosen-token"),
        ({"behavior_logprobs": (-0.99, None, -2.99, None)}, "misaligned chosen-token"),
        (
            {"behavior_logprobs": (-0.99, -9999.0, -2.99, None)},
            "misaligned chosen-token",
        ),
        ({"behavior_logprobs": (-0.99, -1.99, -2.99)}, "alignment length"),
        ({"planner_adapter_name": "planner-next"}, "planner version report"),
        ({"planner_adapter_name": None}, "missing planner version"),
        ({"loss_token_mask": (True, True, True, True)}, "loss token mask"),
        ({"sampling": None}, "non-P0 sampling"),
        ({"raw_budgets": (8,)}, "clamped subgoal schedule"),
        ({"G": 1.0}, "plan return"),
    ],
)
def test_rejects_plan_mutation(mutation, message):
    record, ledger, _ = grid_case("terminated", 3)
    (plan,) = record.plans
    if "sampling" in mutation:
        mutation = {"sampling": replace(plan.sampling, logprobs_mode="raw_logits")}
    with pytest.raises(RecordError, match=message):
        validate_record(replace(record, plans=(replace(plan, **mutation),)), ledger)


def test_rejects_duplicate_choice_and_second_reset_sample():
    record, ledger, _ = grid_case("terminated", 3)
    (plan,) = record.plans
    with pytest.raises(RecordError, match="duplicate response choice"):
        validate_record(replace(record, plans=(plan, plan)), ledger)
    duplicate_id = scoped_id(ATTEMPT, "new-id")
    second = replace(
        plan,
        request_id=duplicate_id,
        plan_id=duplicate_id,
        subgoals=tuple(replace(goal, plan_id=duplicate_id) for goal in plan.subgoals),
    )
    with pytest.raises(RecordError, match="repeated reset plan"):
        validate_record(replace(record, plans=(plan, second)), ledger)


def test_rejects_double_expansion_and_reordered_images():
    record, ledger, frozen = grid_case("terminated", 3)
    (plan,) = record.plans
    for mutation in (
        replace(plan, prompt_token_ids=EXPANDED + EXPANDED),
        replace(plan, render=replace(plan.render, images=plan.render.images[::-1])),
    ):
        with pytest.raises(RecordError, match="saved expanded prompt differs"):
            validate_a4(
                replace(record, plans=(mutation,)), ledger, render_prompt=frozen.render
            )


def test_rejects_wrong_frozen_probability_or_critic_before_optimizer():
    record, ledger, frozen = grid_case("terminated", 3)
    with pytest.raises(RecordError, match="served/actor logprob mismatch"):
        replay_record(
            record,
            ledger,
            replace(frozen, planner=lambda *_args: (-2.0, -1.0, -3.0, None)),
        )
    with pytest.raises(RecordError, match="frozen old critic mismatch"):
        replay_record(
            record,
            ledger,
            replace(
                frozen, executor=lambda *args: replace(frozen.executor(*args), value=50)
            ),
        )


def test_result_query_uses_same_id_without_submission():
    journal = RequestJournal(ATTEMPT)
    request_id = scoped_id(ATTEMPT, "sample")
    request = journal.submit(request_id, "server-1", {"seed": 4})
    assert journal.query(request_id, "server-1").status == "pending"
    journal.complete(request_id, "server-1", {"choices": ["first", "second"]})
    journal.accept_choice(request_id, "server-1", 0)
    result = journal.query(request_id, "server-1")
    assert (result.request, result.status, result.result) == (
        request,
        "completed",
        {"choices": ["first", "second"]},
    )
    result.result["choices"].clear()
    assert journal.query(request_id, "server-1").result == {
        "choices": ["first", "second"]
    }
    with pytest.raises(RecordError, match="reused request ID"):
        journal.submit(request_id, "server-1", {"seed": 4})
    with pytest.raises(RecordError, match="duplicate response choice"):
        journal.accept_choice(request_id, "server-1", 0)
    journal.accept_choice(request_id, "server-1", 1)


def test_transport_retry_deduplicates_with_same_id_and_payload_hash():
    journal = RequestJournal(ATTEMPT)
    request_id = scoped_id(ATTEMPT, "sample")
    request = journal.submit(request_id, "server-1", {"seed": 4, "n": 2})
    pending = journal.transport_retry(request_id, "server-1", {"n": 2, "seed": 4})
    assert (pending.request, pending.status) == (request, "pending")
    journal.complete(request_id, "server-1", ["frozen result"])
    completed = journal.transport_retry(request_id, "server-1", {"n": 2, "seed": 4})
    assert (completed.request, completed.status, completed.result) == (
        request,
        "completed",
        ["frozen result"],
    )
    with pytest.raises(RecordError, match="conflicting completed result"):
        journal.complete(request_id, "server-1", ["unexpected second sample"])
    with pytest.raises(RecordError, match="different content hash"):
        journal.transport_retry(request_id, "server-1", {"n": 2, "seed": 5})
    with pytest.raises(RecordError, match="unknown request on server instance"):
        journal.transport_retry(request_id, "server-2", {"n": 2, "seed": 4})


def test_resample_requires_new_attempt_and_fences_late_old_reply_and_actions():
    journal = RequestJournal(ATTEMPT)
    old_id = scoped_id(ATTEMPT, "sample")
    payload = {"seed": 4}
    old = journal.submit(old_id, "server-1", payload)
    journal.claim_action(ATTEMPT, "episode", 0, 0)
    with pytest.raises(RecordError, match="duplicate environment action"):
        journal.claim_action(ATTEMPT, "episode", 0, 0)
    journal.expire(old_id, "server-1")
    with pytest.raises(RecordError, match="expired or fenced"):
        journal.transport_retry(old_id, "server-1", payload)
    with pytest.raises(RecordError, match="requires a new attempt"):
        journal.begin_recovery(ATTEMPT)
    next_attempt = Attempt(4, 26)
    journal.begin_recovery(next_attempt)
    with pytest.raises(RecordError, match="new submission identity"):
        journal.submit(old_id, "server-2", payload)
    new_id = scoped_id(next_attempt, "sample")
    assert journal.submit(new_id, "server-2", payload).content_hash == old.content_hash
    expired = journal.query(old_id, "server-1")
    assert (expired.request, expired.status, expired.result) == (old, "expired", None)
    journal.complete(new_id, "server-2", ["new result"])
    journal.accept_choice(new_id, "server-2", 0)
    journal.claim_action(next_attempt, "reset-episode", 0, 0)
    with pytest.raises(RecordError, match="must reset the episode identity"):
        journal.claim_action(next_attempt, "episode", 0, 0)
    with pytest.raises(RecordError, match="late response"):
        journal.accept_choice(old_id, "server-1", 0)
    with pytest.raises(RecordError, match="fenced environment action"):
        journal.claim_action(ATTEMPT, "episode", 0, 1)
