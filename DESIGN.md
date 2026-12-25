# Recipe B detailed design — record, replay and update

This condenses Decision 4 and implementation appendix A1–A4 for code review.
Where earlier proposals used different names, this document uses the Python
fields in this snapshot. Deployment experiments and capacity estimates are not
part of the interface.

## A4: one record, three levels of identity

| Level | What to check |
| --- | --- |
| Attempt | Resolve `batch.attempt` through `ledger.behavior_bundle`. Check `bundle_id`, the served planner adapter `P` and executor version `E`. A retry is not another row of the previous attempt. |
| Episode | `A4Record.slots` describes scheduled resets. Join `plans` to `batch.episodes` by episode ID, not array position. A service failure need not produce an executed episode. |
| Chunk | `(episode_id, chunk_ordinal)` identifies a score row within the record. `subgoal.plan_id` and `subgoal_id` identify its owner. Keep the original trace, inputs, reward slots, observations and both version reports. |

### Collection and first done

`collect` calls `_rollout` for each active episode. It advances the schedule
only after a complete nonterminal chunk exhausts a subgoal's budget. The
environment returns per-action `terminated` and `truncated` flags **before**
any reduction. `TrajectoryRecorder.record_chunk` snapshots the inputs;
`seal` derives segments and validates the batch. `validate_record` also
checks the plan, trace and observation chain.

Keep three counts separate: chunk width, actions actually stepped, and the
valid prefix through the first done slot, inclusive. If the simulator steps
past done, retain that evidence in `raw_rewards` and `executed_action_count`,
but do not train on the tail. `execution_mask` selects the valid prefix, not
the raw physical count. Segment ranges use half-open intervals. Both flags
come from the same first done slot, not an OR over the entire chunk.

### Worked example: second subgoal ends midway

| Subgoal | Width | Executed | Valid rewards | Environment range |
| --- | ---: | ---: | --- | --- |
| First | 10 | 10 | 1 through 10 | `[0, 10)` |
| Second | 10 | 5 or 10 | 11 through 15 | `[10, 15)` |

The first done step is **14** (zero-based). The boundary observation is at
slot 4 of chunk 1. A later flag of the opposite kind cannot change this result.
The chunk rewards are 55 and 65; the planner return is `55 + 0.99 * 65 = 119.35`.
Discount once per chunk, not per action or per subgoal. These synthetic rewards
make a shifted boundary visible. See [the four cases](tests/unit_tests/test_recipe_b_mid_chunk.py)
and [the full position grid](tests/unit_tests/test_recipe_b_record.py#L326).

### Replay and version checks

1. `replay_record` checks the frozen scorer bundle against the ledger **before**
   scoring. A mismatch in either policy must reject the batch. A missing or
   inconsistent service version at collection discards the attempt.
2. Planner replay uses the saved expanded prompt, generated IDs and loss mask.
   Do not regenerate a plan. The response choice index is `sample_index`;
   the Python fields for the selected scores and their mask are
   `behavior_logprobs` and `loss_token_mask`.
3. `replay_executor_chunk` calls the supplied executor with `subgoal_id`,
   `subgoal_text` and a copy of `forward_inputs`. It does **not** select model
   versions. `replay_record` additionally passes the recorded trace to the
   frozen executor and checks log probabilities and critic values. The CPU
   fixture compares trace identity, subgoal and conditioning digest.
4. An open sampling boundary needs the saved bootstrap condition and value.
   In this draft the last chunk with either first-done flag stops GAE carry.
   Do not infer a bootstrap from a later auto-reset observation.

### Two-policy update

`run_update` checks score identities. The planner compares eligible plans from
the same reset using a leave-one-out baseline; only eligible tokens contribute.
The executor computes chunk-level advantages backwards across subgoal switches.
The action-prefix mask and model trace likelihood mask serve different purposes.
One episode suffices for replay; the planner loss requires scheduled groups of
four. A frozen-only score pass does not step either optimizer.

## Publication and restart

The following is the joint runner contract, not an end-to-end result of this
test suite. Close admission, drain outstanding requests, seal under pair N,
and update both actors. Stage a checkpoint for the next step. Publish both
versions, then check every expected replica's version, model digest and probe
result before admitting new work. `RecoveryLedger.stage`, `verify_replicas`,
`commit` and `open_gate` separate these decisions.

If one service fails or a reply is lost, keep admission closed. Reconcile with
the committed checkpoint, not the newest file or one service's version alone.
Never repeat an environment action just because its acknowledgement was lost.
A mixed pair, missing rank, stale writer or uncertain action must not silently
enter training. Fault injection against live services remains a separate check.
