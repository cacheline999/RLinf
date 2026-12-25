"""Positionwise golden assertions on the local runner's optimizer payloads."""

from dataclasses import astuple, replace
from math import log

import pytest

from recipe_b_golden import (
    Episode,
    Transition,
    make_record,
    optimizer_case,
    shifted_scores,
)
from rlinf.data.schema.recipe_b_trajectory import RecordError
from rlinf.data.schema.recipe_b_update import (
    ReplayParity,
    _ratio_loss,
    replay_record,
    run_update,
)


@pytest.mark.parametrize(
    "current, advantage, reason",
    [(1000.0, 1.0, "non-finite PPO ratio"), (1.0, 1e308, "non-finite PPO loss")],
)
def test_ppo_rejects_overflow_in_ratio_or_objective(current, advantage, reason):
    with pytest.raises(RecordError, match=reason):
        _ratio_loss(current, 0, advantage, (0.2, 0.2))


@pytest.mark.parametrize(
    "changes, reason",
    [
        (dict(planner=lambda *args: ()), "scorer logprob alignment or finite value"),
        (dict(planner=lambda *args: (1.0,)), "invalid frozen planner score"),
        (dict(bootstrap=lambda *args: 999.0), "frozen tail bootstrap mismatch"),
    ],
)
def test_replay_rejects_invalid_frozen_scores(changes, reason):
    record, ledger, frozen = optimizer_case()
    with pytest.raises(RecordError, match=reason):
        replay_record(record, ledger, replace(frozen, **changes))


def test_replay_uses_declared_executor_reduced_score_tolerance():
    record, ledger, frozen = optimizer_case()

    def shifted(trace, *args):
        scores = frozen.executor(trace, *args)
        return replace(
            scores,
            logprobs=tuple(
                trace.behavior_logprobs[index] - (0.05 if index == 0 else 0)
                if used
                else value
                for index, (used, value) in enumerate(
                    zip(trace.logprob_mask, scores.logprobs)
                )
            ),
        )

    shifted_frozen = replace(frozen, executor=shifted)
    with pytest.raises(RecordError, match="executor logprob mismatch"):
        replay_record(record, ledger, shifted_frozen)
    production = replace(
        shifted_frozen,
        parity=ReplayParity(
            planner_max=0.25,
            planner_q99=0.08,
            executor_atol=0.10,
            executor_reduced=True,
        ),
    )
    replay_record(record, ledger, production)
    with pytest.raises(RecordError, match="executor logprob mismatch"):
        replay_record(
            record,
            ledger,
            replace(production, parity=replace(production.parity, executor_atol=0.04)),
        )


def test_update_requires_current_score_identity_match():
    record, ledger, frozen = optimizer_case()
    old, _ = replay_record(record, ledger, frozen)
    with pytest.raises(
        RecordError, match="current scores do not match record identities"
    ):
        run_update(record, ledger, frozen, current=replace(old, planner={}))


def test_update_requires_complete_reset_quartet():
    record, ledger, frozen = make_record(
        (Episode("alone", "reset", "ok", (Transition((1,), 0, "terminated"),)),)
    )
    with pytest.raises(RecordError, match="P0 requires scheduled reset quartets"):
        run_update(record, ledger, frozen)


def test_optimizer_receives_hand_calculated_planner_and_executor_rows():
    record, ledger, frozen = optimizer_case()
    old, _ = replay_record(record, ledger, frozen)
    planner_calls, executor_calls = [], []
    result = run_update(
        record,
        ledger,
        frozen,
        current=shifted_scores(old),
        planner_optimizer=planner_calls.append,
        executor_optimizer=executor_calls.append,
    )
    assert planner_calls == [result.planner]
    assert executor_calls == [result.executor]
    planner, executor = planner_calls[0], executor_calls[0]

    # G_ok = 1 + .99*2 = 2.98, G_keep = -1. Only these two enter RLOO.
    # Each peer is the other's baseline. reset-B has just one eligible plan.
    # Lists use original token positions, including EOS and the unexecuted open segment.
    planner_expected = [
        (
            "ok",
            "reset-A",
            2.98,
            -1.0,
            3.98,
            (-0.99, -1.99, -2.99, None),
            (-1, -2, -3, None),
            (True, True, True, False),
            (True, True, True, False),
        ),
        (
            "keep",
            "reset-A",
            -1.0,
            2.98,
            -3.98,
            (-3.99, None),
            (-4, None),
            (True, False),
            (True, False),
        ),
        (
            "parse",
            "reset-A",
            0.25,
            None,
            0,
            (-4.99, None),
            (-5, None),
            (False, False),
            (False, False),
        ),
        ("length", "reset-A", 0.5, None, 0, (-5.99,), (-6,), (False,), (False,)),
        (
            "open",
            "reset-B",
            0.0,
            None,
            0,
            (-0.99, -1.99, -2.99, None),
            (-1, -2, -3, None),
            (True, True, False, False),
            (False, False, False, False),
        ),
        (
            "parse-B",
            "reset-B",
            0.0,
            None,
            0,
            (-4.99, None),
            (-5, None),
            (False, False),
            (False, False),
        ),
        ("length-B", "reset-B", 0.0, None, 0, (-5.99,), (-6,), (False,), (False,)),
    ]
    assert len(planner.rows) == len(planner_expected)
    for row, expected in zip(planner.rows, planner_expected):
        assert (
            row.episode_id,
            row.reset_state_id,
            row.G,
            row.baseline,
            row.advantage,
            row.served_old,
            row.actor_old,
            row.record_mask,
            row.optimizer_mask,
        ) == expected
    assert planner.undersized_groups == ("reset-B",)
    # Negative surrogate uses max(-ratio*A, -clipped_ratio*A) positionwise.
    # .7 on positive A keeps the raw value, 1.5 saturates at 1.28, .5 on negative A uses .8.
    planner_positions = [
        (
            (0.7, 0.8, -2.786, -3.184, -2.786),
            (1.5, 1.28, -5.97, -5.0944, -5.0944),
            (1.1, 1.1, -4.378, -4.378, -4.378),
            None,
        ),
        ((0.5, 0.8, 1.99, 3.184, 3.184), None),
        (None, None),
        (None,),
        (None, None, None, None),
        (None, None),
        (None,),
    ]
    for row, positions in zip(planner.rows, planner_positions):
        assert len(row.positions) == len(positions)
        for actual, expected in zip(row.positions, positions):
            if expected is None:
                assert actual is None
            else:
                assert astuple(actual) == pytest.approx(expected, abs=1e-12)
    assert planner.rows[0].current[:3] == pytest.approx(
        (-1 + log(0.7), -2 + log(1.5), -3 + log(1.1))
    )
    assert planner.rows[1].current[0] == pytest.approx(-4 + log(0.5))
    assert planner.denominator == 512
    assert planner.loss == pytest.approx(-0.0177234375)

    # Columns: key, physical prefix used for rewards, R, done, tail bootstrap, Vnext,
    # served V, frozen V, current V, GAE, return, and served/actor reduced logp.
    # Terminal/truncated Vnext=0. A_ok1=2-1=1, A_ok0=1+.99*1-.5+.99*1=2.48.
    # A_open=0+.99*.5-.75=-.255. Fallback rows still train the executor.
    chunk_expected = [
        (("ok", 0), 10, 1, False, 0, 1, 0.51, 0.5, 1.0, 2.48, 2.98, -19.09, -19.1),
        (("ok", 1), 3, 2, True, 0, 0, 1.01, 1.0, 0.75, 1, 2, -19.19, -19.2),
        (("keep", 0), 2, -1, True, 0, 0, 0.51, 0.5, 0.0, -1.5, -1, -19.29, -19.3),
        (("parse", 0), 1, 0.25, True, 0, 0, 0.01, 0.0, 0.25, 0.25, 0.25, -19.39, -19.4),
        (("length", 0), 1, 0.5, True, 0, 0, 1.01, 1.0, 1.0, -0.5, 0.5, -19.49, -19.5),
        (
            ("open", 0),
            10,
            0,
            False,
            0.5,
            0.5,
            0.76,
            0.75,
            0.5,
            -0.255,
            0.495,
            -19.59,
            -19.6,
        ),
        (("parse-B", 0), 1, 0, True, 0, 0, 0.01, 0.0, 0.0, 0, 0, -19.69, -19.7),
        (("length-B", 0), 1, 0, True, 0, 0, 0.01, 0.0, 0.0, 0, 0, -19.79, -19.8),
    ]
    # Chunk probability is the sum of its ten cropped policy slots, even when k=1.
    # Value clip uses the frozen V +/- .2, then max of both Huber losses (quadratic here).
    # For example ok0 clips 1.0 to .7 and yields .5*(.7-2.98)^2=2.5992.
    policy_expected = [
        (1.5, 1.2, -3.72, -2.976, -2.976),
        (0.5, 0.8, -0.5, -0.8, -0.5),
        (0.5, 0.8, 0.75, 1.2, 1.2),
        (1.1, 1.1, -0.275, -0.275, -0.275),
        (1.5, 1.2, 0.75, 0.6, 0.75),
        (0.5, 0.8, 0.1275, 0.204, 0.204),
        (1, 1, 0, 0, 0),
        (1, 1, 0, 0, 0),
    ]
    value_expected = [
        (0.7, 1.9602, 2.5992, 2.5992),
        (0.8, 0.78125, 0.72, 0.78125),
        (0.3, 0.5, 0.845, 0.845),
        (0.2, 0.0, 0.00125, 0.00125),
        (1.0, 0.125, 0.125, 0.125),
        (0.55, 0.0000125, 0.0015125, 0.0015125),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    ]
    served_first = (-1.09, -1.19, -1.29, -1.39, -1.49, -1.59, -1.69, -1.79)
    actor_first = (-1.1, -1.2, -1.3, -1.4, -1.5, -1.6, -1.7, -1.8)
    assert len(executor.rows) == len(chunk_expected)
    for index, (row, expected, policy, value) in enumerate(
        zip(executor.rows, chunk_expected, policy_expected, value_expected)
    ):
        key, count, reward, done, *scalars = expected
        assert (row.key, row.reward, row.done, row.critic_mask) == (
            key,
            reward,
            done,
            True,
        )
        assert row.action_mask == (True,) * count + (False,) * (10 - count)
        assert row.logprob_mask == (True,) * 10 + (False,)
        assert row.served_bootstrap == (0.51 if key == ("open", 0) else 0.0)
        assert (
            row.bootstrap,
            row.next_value,
            row.served_old_value,
            row.old_value,
            row.current_value,
            row.advantage,
            row.returns,
            row.served_old_reduced,
            row.actor_old_reduced,
        ) == pytest.approx(scalars, abs=1e-12)
        assert row.served_old[:-1] == pytest.approx(
            (served_first[index],) + (-2,) * 9, abs=1e-12
        )
        assert row.actor_old == (actor_first[index],) + (-2,) * 9 + (None,)
        assert row.current[:-1] == pytest.approx(
            (actor_first[index] + log(policy[0]),) + (-2,) * 9, abs=1e-12
        )
        assert row.served_old[-1] is row.current[-1] is None
        assert row.current_reduced == pytest.approx(
            scalars[-1] + log(policy[0]), abs=1e-12
        )
        assert astuple(row.policy) == pytest.approx(policy, abs=1e-12)
        assert (
            row.value_clipped,
            row.value_loss_unclipped,
            row.value_loss_clipped,
            row.value_loss,
        ) == pytest.approx(value, abs=1e-12)
    assert executor.policy_denominator == executor.value_denominator == 8
    assert executor.policy_loss == pytest.approx(-0.199625)
    assert executor.value_loss == pytest.approx(0.5441515625)
    assert result.non_keep.step == 7
    assert result.non_keep.executed_episode_ids == ("ok", "open")
    assert result.non_keep.service_failed_episode_ids == ("failed",)
    assert result.non_keep.fallback_episode_ids == (
        "length",
        "length-B",
        "parse",
        "parse-B",
    )
    assert result.non_keep.keep_episode_ids == ("keep",)
    assert (
        result.non_keep.numerator,
        result.non_keep.total,
        result.non_keep.ratio,
        result.non_keep.passes_a7,
    ) == (2, 8, 0.25, False)


def test_noop_uses_actor_old_denominator_without_optimizer_calls():
    record, ledger, frozen = optimizer_case()
    unchanged_scores, _ = replay_record(record, ledger, frozen)
    calls = []
    result = run_update(
        record,
        ledger,
        frozen,
        current=unchanged_scores,
        step_optimizers=False,
        planner_optimizer=calls.append,
        executor_optimizer=calls.append,
    )
    assert calls == []
    assert all(
        position.ratio == 1 and position.loss == -row.advantage
        for row in result.planner.rows
        for position in row.positions
        if position is not None
    )
    for row, expected in zip(
        result.executor.rows, (3.0752, 0.5, 1.125, 0.03125, 0.125, 0.0325125, 0, 0)
    ):
        assert row.policy.ratio == 1
        assert row.policy.loss == -row.advantage
        assert row.value_loss == pytest.approx(expected)
    assert result.planner.loss == pytest.approx(-0.015546875)
    assert result.executor.policy_loss == pytest.approx(-0.184375)
    assert result.executor.value_loss == pytest.approx(0.6111203125)


def test_all_service_failures_skip_both_optimizers_and_count_in_denominator():
    record, ledger, frozen = make_record(
        tuple(
            Episode(f"failed-{index}", "reset", "service_failed") for index in range(4)
        )
    )
    old, _ = replay_record(record, ledger, frozen)
    calls = []
    update = run_update(
        record,
        ledger,
        frozen,
        current=old,
        planner_optimizer=calls.append,
        executor_optimizer=calls.append,
    )
    assert calls == []
    assert update.planner.undersized_groups == ("reset",)
    assert (
        update.planner.denominator
        == update.executor.policy_denominator
        == update.executor.value_denominator
        == 0
    )
    assert (
        update.planner.loss
        == update.executor.policy_loss
        == update.executor.value_loss
        == 0
    )
    assert update.planner.rows == update.executor.rows == ()
    assert (
        update.non_keep.numerator,
        update.non_keep.total,
        update.non_keep.passes_a7,
    ) == (0, 4, False)


def test_single_member_group_skips_planner_but_not_executor():
    record, ledger, frozen = optimizer_case()
    slots = tuple(slot for slot in record.slots if slot.reset_state_id == "reset-B")
    names = {slot.episode_id for slot in slots}
    batch = replace(
        record.batch,
        episodes=tuple(
            episode for episode in record.batch.episodes if episode.episode_id in names
        ),
    )
    record = replace(
        record,
        slots=slots,
        batch=batch,
        plans=tuple(plan for plan in record.plans if plan.episode_id in names),
    )
    old, _ = replay_record(record, ledger, frozen)
    planner_calls, executor_calls = [], []
    update = run_update(
        record,
        ledger,
        frozen,
        current=old,
        planner_optimizer=planner_calls.append,
        executor_optimizer=executor_calls.append,
    )
    assert planner_calls == []
    assert executor_calls == [update.executor]
    assert update.planner.denominator == 0
    assert update.planner.rows[0].baseline is None
    assert update.planner.rows[0].optimizer_mask == (False,) * 4


@pytest.mark.parametrize(("non_keep", "passes"), [(1, False), (2, True), (3, True)])
def test_non_keep_gate_is_per_step_and_includes_failures_and_fallback(non_keep, passes):
    statuses = (
        ("ok",) * non_keep + ("parse_failed",) + ("service_failed",) * (3 - non_keep)
    )
    specs = tuple(
        Episode(
            f"episode-{index}",
            "reset",
            status,
            () if status == "service_failed" else (Transition((1,), 0, "terminated"),),
        )
        for index, status in enumerate(statuses)
    )
    record, ledger, frozen = make_record(specs, unused_choice=True, step=103 + non_keep)
    metric = run_update(record, ledger, frozen).non_keep
    assert (metric.step, metric.numerator, metric.total, metric.passes_a7) == (
        103 + non_keep,
        non_keep,
        4,
        passes,
    )
    assert (
        len(
            metric.executed_episode_ids
            + metric.fallback_episode_ids
            + metric.service_failed_episode_ids
        )
        == 4
    )


def test_rejects_invalid_current_inputs_before_either_optimizer():
    record, ledger, frozen = optimizer_case()
    old, _ = replay_record(record, ledger, frozen)
    executor = dict(old.executor)
    executor["ok", 1] = replace(executor["ok", 1], value=float("nan"))
    calls = []
    with pytest.raises(RecordError, match="invalid current executor value"):
        run_update(
            record,
            ledger,
            frozen,
            current=replace(old, executor=executor),
            planner_optimizer=calls.append,
            executor_optimizer=calls.append,
        )
    assert not calls
