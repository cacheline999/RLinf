"""RFC 1960: check the second subgoal through the full CPU replay path."""

from dataclasses import replace

import pytest

from recipe_b_golden import grid_case
from rlinf.data.schema.recipe_b_record import chunk_reward, execution_mask
from rlinf.data.schema.recipe_b_trajectory import FirstDone, RecordError
from rlinf.data.schema.recipe_b_update import replay_record


@pytest.mark.parametrize("stepped_tail", [False, True])
@pytest.mark.parametrize("done", ["terminated", "truncated"])
def test_second_subgoal_mid_chunk(done, stepped_tail):
    record, ledger, frozen = grid_case(done, 5, stepped_tail=stepped_tail)
    (episode,) = record.batch.episodes
    first, second = episode.chunks
    assert first.subgoal.subgoal_id != second.subgoal.subgoal_id
    assert second.executed_action_count == (10 if stepped_tail else 5)
    assert execution_mask(second) == (True,) * 5 + (False,) * 5
    assert episode.first_done == FirstDone(14, done == "terminated", done == "truncated")
    assert episode.segments[1].rewards == (11, 12, 13, 14, 15)
    assert chunk_reward(second) == 65
    assert record.plans[0].G == pytest.approx(55 + 0.99 * 65)

    scores, _ = replay_record(record, ledger, frozen)
    assert (episode.episode_id, 1) in scores.executor
    for field in ("P", "E"):
        wrong = replace(frozen.bundle, **{field: "another-version"})
        with pytest.raises(RecordError, match="wrong frozen scorer bundle"):
            replay_record(record, ledger, replace(frozen, bundle=wrong))
