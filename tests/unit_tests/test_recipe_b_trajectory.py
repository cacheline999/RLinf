"""Run with python3 tests/unit_tests/test_recipe_b_trajectory.py -v."""

import unittest
from dataclasses import replace
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

schema = SimpleNamespace(
    **run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "rlinf/data/schema/recipe_b_trajectory.py"
        )
    )
)

ATTEMPT = schema.Attempt(3, 25)
EPISODE = "episode-0"
SUBGOALS = (
    schema.Subgoal("plan-0", "subgoal-0", "Lift the cup", 1),
    schema.Subgoal("plan-0", "subgoal-1", "Set it on the tray", None),
)
CONTINUE = schema.StepFlags("pre_fold", (False,) * 10, (False,) * 10)
END = schema.StepFlags(
    "pre_fold",
    (False, False, True) + (False,) * 7,
    (False,) * 9 + (True,),
)


class MemoryLedger:
    def __init__(self):
        self.started = {ATTEMPT: ("N", "N+1")}
        self.committed = {
            "N": schema.BehaviorBundle("N", "planner-old", "executor-old"),
            "N+1": schema.BehaviorBundle("N+1", "planner-next", "executor-next"),
        }
        self.discarded = {}

    def behavior_bundle(self, attempt):
        if attempt in self.discarded:
            raise schema.VersionReportError("ledger attempt was discarded")
        behavior_id, _target_id = self.started[attempt]
        return self.committed[behavior_id]

    def discard_attempt(self, attempt, reason):
        self.discarded[attempt] = reason


class Planner:
    def __init__(self):
        self.subgoals = SUBGOALS

    def update(self):
        self.subgoals = (schema.Subgoal("plan-next", "new", "Move the bowl", None),)

    def sample(self):
        return self.subgoals


def raw_chunk(ordinal, subgoal):
    return {
        "episode_id": EPISODE,
        "subgoal": subgoal,
        "rewards": tuple(range(1, 11)) if ordinal == 0 else (11, -12, 13) + (0,) * 7,
        "valid_action_count": (10, 3)[ordinal],
        "flags": (CONTINUE, END)[ordinal],
        "forward_inputs": {
            "tokenized_prompt": [[21 + ordinal, 32, 0]],
            "tokenized_prompt_mask": [[True, True, False]],
        },
        "planner_adapter_name": "planner-old",
        "executor_version": "executor-old",
    }


class RecipeBTrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.ledger = MemoryLedger()

    def recorder(self):
        return schema.TrajectoryRecorder(self.ledger, ATTEMPT, chunk_width=10)

    def collect(self):
        recorder = self.recorder()
        for ordinal, subgoal in enumerate(SUBGOALS):
            recorder.record_chunk(**raw_chunk(ordinal, subgoal))
        return recorder.seal()

    def test_raw_chunk_guard_rejections(self):
        for changes, reason in (
            (dict(valid_action_count=0, rewards=(0,) * 10), "nonempty prefix"),
            (dict(rewards=(float("inf"),) + (0,) * 9), "rewards must be finite"),
            (
                dict(flags=replace(CONTINUE, terminated=(0,) + (False,) * 9)),
                "per-action booleans",
            ),
            (dict(valid_action_count=9, rewards=(0,) * 10), "partial valid prefix"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(schema.RecordError, reason),
            ):
                self.recorder().record_chunk(**(raw_chunk(0, SUBGOALS[0]) | changes))

    def test_recorder_rejects_wrong_width_and_late_writes(self):
        with self.assertRaisesRegex(schema.RecordError, "chunk width must be positive"):
            schema.TrajectoryRecorder(self.ledger, ATTEMPT, chunk_width=0)
        recorder = self.recorder()
        recorder.record_chunk(**raw_chunk(0, SUBGOALS[0]))
        with self.assertRaisesRegex(schema.RecordError, "requires a first-done event"):
            recorder.seal()
        recorder = self.recorder()
        recorder.record_chunk(**raw_chunk(1, SUBGOALS[1]))
        with self.assertRaisesRegex(
            schema.RecordError, "follows the episode's first-done event"
        ):
            recorder.record_chunk(**raw_chunk(0, SUBGOALS[0]))
        recorder.seal()
        with self.assertRaisesRegex(schema.RecordError, "batch was already sealed"):
            recorder.seal()

    def test_validate_rejects_batch_metadata_and_boundary_errors(self):
        batch = self.collect()
        episode = batch.episodes[0]
        first, last = episode.chunks
        for malformed, reason in (
            (replace(batch, schema_version=2), "schema-version-1"),
            (replace(batch, bundle_id="wrong"), "committed behavior bundle"),
            (replace(batch, episodes=(episode, episode)), "unique, nonempty episodes"),
            (
                replace(
                    batch,
                    episodes=(
                        replace(
                            episode, chunks=(first, replace(last, chunk_ordinal=0))
                        ),
                    ),
                ),
                "wrong episode identity or ordinal",
            ),
            (
                replace(
                    batch,
                    episodes=(
                        replace(
                            episode,
                            chunks=(first, last, replace(first, chunk_ordinal=2)),
                        ),
                    ),
                ),
                "follows the episode's first-done event",
            ),
            (
                replace(
                    batch,
                    episodes=(
                        replace(
                            episode,
                            segments=(
                                replace(episode.segments[0], chunk_range=(1, 2)),
                            ),
                        ),
                    ),
                ),
                "segment chunk ranges must tile",
            ),
            (
                replace(
                    batch, episodes=(replace(episode, segments=episode.segments[:-1]),)
                ),
                "segment chunk ranges must tile",
            ),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(schema.RecordError, reason),
            ):
                schema.validate_batch(malformed, self.ledger)
        with self.assertRaisesRegex(schema.RecordError, "unknown open episode"):
            schema.validate_batch(
                batch, self.ledger, open_episodes=frozenset({"absent"})
            )

    def test_replay_requires_saved_prompt_and_compatible_shapes(self):
        for inputs, reason in (
            ({}, "missing executor prompt input"),
            (
                {"tokenized_prompt": [[42]], "tokenized_prompt_mask": []},
                "prompt mask shape mismatch",
            ),
            (
                {"tokenized_prompt": 42, "tokenized_prompt_mask": True},
                "prompt mask shape or dtype mismatch",
            ),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(schema.RecordError, reason),
            ):
                schema._prompt_snapshot(inputs)

    def test_collect_early_done_and_replay_after_planner_update(self):
        recorder = self.recorder()
        planner = Planner()
        for ordinal, subgoal in enumerate(planner.sample()):
            inputs = raw_chunk(ordinal, subgoal)
            recorder.record_chunk(**inputs)
            inputs["forward_inputs"]["tokenized_prompt"][0][0] = 999
            inputs["forward_inputs"]["tokenized_prompt_mask"][0][0] = False

        batch = recorder.seal()
        schema.validate_batch(batch, self.ledger)
        self.assertEqual((batch.schema_version, batch.chunk_width), (1, 10))
        self.assertEqual((batch.attempt, batch.bundle_id), (ATTEMPT, "N"))
        (episode,) = batch.episodes
        self.assertEqual(
            [(chunk.episode_id, chunk.chunk_ordinal) for chunk in episode.chunks],
            [(EPISODE, 0), (EPISODE, 1)],
        )
        self.assertEqual(
            [list(range(chunk.valid_action_count)) for chunk in episode.chunks],
            [list(range(10)), [0, 1, 2]],
        )
        self.assertEqual(
            [segment.subgoal for segment in episode.segments], list(SUBGOALS)
        )
        self.assertEqual(
            [segment.chunk_range for segment in episode.segments], [(0, 1), (1, 2)]
        )
        self.assertEqual(
            [segment.env_step_range for segment in episode.segments],
            [(0, 10), (10, 13)],
        )
        self.assertEqual(
            [segment.rewards for segment in episode.segments],
            [tuple(range(1, 11)), (11, -12, 13)],
        )
        self.assertEqual(episode.chunks[1].rewards, (11, -12, 13, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(episode.first_done, schema.FirstDone(12, True, False))
        self.assertEqual(
            [
                (chunk.planner_adapter_name, chunk.executor_version)
                for chunk in episode.chunks
            ],
            [("planner-old", "executor-old")] * 2,
        )

        calls = []

        def executor(**inputs):
            calls.append(inputs)

        planner.update()
        self.assertEqual(planner.sample()[0].subgoal_id, "new")
        for chunk in episode.chunks:
            schema.replay_executor_chunk(chunk, executor)
        self.assertEqual(len(calls), 2)
        for ordinal, (call, chunk) in enumerate(zip(calls, episode.chunks)):
            self.assertEqual(call["subgoal_id"], SUBGOALS[ordinal].subgoal_id)
            self.assertEqual(call["subgoal_text"], SUBGOALS[ordinal].subgoal_text)
            self.assertEqual(call["forward_inputs"], chunk.forward_inputs)
            self.assertEqual(
                call["forward_inputs"],
                {
                    "tokenized_prompt": [[21 + ordinal, 32, 0]],
                    "tokenized_prompt_mask": [[True, True, False]],
                },
            )

    def test_rejects_nonzero_invalid_reward_at_collection_and_validation(self):
        recorder = self.recorder()
        recorder.record_chunk(**raw_chunk(0, SUBGOALS[0]))
        invalid = raw_chunk(1, SUBGOALS[1])
        invalid["rewards"] = (11, -12, 13, 999) + (0,) * 6
        with self.assertRaisesRegex(
            schema.RecordError, "nonzero reward in an invalid action slot"
        ):
            recorder.record_chunk(**invalid)

        batch = self.collect()
        (episode,) = batch.episodes
        self.assert_invalid_episode(
            batch,
            replace(
                episode,
                chunks=(
                    episode.chunks[0],
                    replace(episode.chunks[1], rewards=invalid["rewards"]),
                ),
            ),
            "nonzero reward in an invalid action slot",
        )

    def test_rejects_shifted_boundary_even_when_ranges_still_tile(self):
        batch = self.collect()
        (episode,) = batch.episodes
        first, second = episode.segments
        self.assert_invalid_episode(
            batch,
            replace(
                episode,
                segments=(
                    replace(first, env_step_range=(0, 11)),
                    replace(second, env_step_range=(11, 13)),
                ),
            ),
            "env-step endpoints disagree with cumulative valid counts",
        )

    def test_rejects_wrong_join_reward_attribution_and_first_done_pair(self):
        batch = self.collect()
        (episode,) = batch.episodes
        first, second = episode.segments
        self.assert_invalid_episode(
            batch,
            replace(episode, segments=(first, replace(second, subgoal=first.subgoal))),
            "chunk-to-segment subgoal join is invalid",
        )
        self.assert_invalid_episode(
            batch,
            replace(
                episode, segments=(first, replace(second, rewards=(11, -12, 13, 0)))
            ),
            "segment rewards must equal the joined valid-slot rewards",
        )
        self.assert_invalid_episode(
            batch,
            replace(episode, first_done=schema.FirstDone(12, True, True)),
            "first-done index or flag pair disagrees with raw flags",
        )

    def test_missing_or_mismatched_service_report_discards_entire_attempt(self):
        for field, service, target_report in (
            ("planner_adapter_name", "planner", "planner-next"),
            ("executor_version", "executor", "executor-next"),
        ):
            for report, reason in (
                (None, f"missing {service} version report"),
                (
                    target_report,
                    f"{service} version report does not match behavior bundle N",
                ),
            ):
                with self.subTest(field=field, report=report):
                    self.ledger = MemoryLedger()
                    recorder = self.recorder()
                    for ordinal, subgoal in enumerate(SUBGOALS):
                        recorder.record_chunk(**raw_chunk(ordinal, subgoal))
                    bad_chunk = raw_chunk(0, SUBGOALS[0])
                    bad_chunk["episode_id"] = "episode-1"
                    if report is None:
                        del bad_chunk[field]
                    else:
                        bad_chunk[field] = report
                    with self.assertRaisesRegex(schema.VersionReportError, reason):
                        recorder.record_chunk(**bad_chunk)
                    self.assertEqual(self.ledger.discarded, {ATTEMPT: reason})
                    with self.assertRaisesRegex(
                        schema.VersionReportError, "collecting attempt was discarded"
                    ):
                        recorder.seal()
                    with self.assertRaisesRegex(
                        schema.VersionReportError, "ledger attempt was discarded"
                    ):
                        self.recorder()

    def test_validator_discards_bad_saved_report(self):
        batch = self.collect()
        (episode,) = batch.episodes
        first, second = episode.chunks
        reason = "missing executor version report"
        with self.assertRaisesRegex(schema.VersionReportError, reason):
            schema.validate_batch(
                replace(
                    batch,
                    episodes=(
                        replace(
                            episode,
                            chunks=(first, replace(second, executor_version=None)),
                        ),
                    ),
                ),
                self.ledger,
            )
        self.assertEqual(self.ledger.discarded, {ATTEMPT: reason})

    def test_rejects_mixed_bundle_or_attempt(self):
        batch = self.collect()
        (episode,) = batch.episodes
        first, second = episode.chunks
        for bad_chunk in (
            replace(second, attempt=schema.Attempt(3, 26)),
            replace(second, bundle_id="N+1"),
        ):
            with self.subTest(
                bad_attempt=bad_chunk.attempt, bad_bundle=bad_chunk.bundle_id
            ):
                self.assert_invalid_episode(
                    batch,
                    replace(episode, chunks=(first, bad_chunk)),
                    "chunk mixes a behavior bundle or attempt into the sealed batch",
                )

    def test_rejects_folded_tail_even_if_labeled_raw(self):
        recorder = self.recorder()
        recorder.record_chunk(**raw_chunk(0, SUBGOALS[0]))
        inputs = raw_chunk(1, SUBGOALS[1])
        folded = schema.StepFlags(
            "chunk_tail",
            (False,) * 9 + (any(END.terminated),),
            (False,) * 9 + (any(END.truncated),),
        )
        self.assertEqual((folded.terminated[-1], folded.truncated[-1]), (True, True))
        for flags, reason in (
            (folded, "pre-fold flags required"),
            (
                replace(folded, source="pre_fold"),
                "raw first-done slot disagrees with valid_action_count",
            ),
            (
                schema.StepFlags("pre_fold", (True,), (True,)),
                "must cover every action slot",
            ),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(schema.RecordError, reason),
            ):
                recorder.record_chunk(**dict(inputs, flags=flags))

    def assert_invalid_episode(self, batch, episode, reason):
        with self.assertRaisesRegex(schema.RecordError, reason):
            schema.validate_batch(replace(batch, episodes=(episode,)), self.ledger)


if __name__ == "__main__":
    unittest.main()
