# Recipe B architecture — who owns the trajectory?

This is a review edition of the RFC #1960 Decision 4 design. The central choice
is **one environment history, two policy views**. A planner samples a schedule
at reset. The executor acts on the current observation, task and scheduled
subgoal. The runner joins both responses to the actions the environment actually
observed. Neither serving backend decides which rewards belong to a plan.

```text
             committed pair N = (planner P, executor E)
                    |                         |
reset + task -> planner (vLLM) -> plan        |
                                  |           v
observation + task + active subgoal -> executor (Omni) -> action chunk
         ^                                                    |
         +-------- environment: observations, flags, rewards <-+
                                  |
                    recorder -> sealed batch + plans + slots
                                  |
                     validate and replay under N
                         /                   \
             planner token loss        executor chunk loss
                         \                   /
                     stage candidate pair N+1
                verify both services before next rollout
```

## Boundaries

| Component | Owns | Does not decide |
| --- | --- | --- |
| Planner adapter | Rendered input IDs, selected output tokens, likelihoods and served adapter name | Which subgoals actually ran |
| Executor adapter | Model actions, environment actions, sampling trace, conditioning and served version | Where the episode ends |
| Environment | Receipt for each chunk, including flags before reduction | Policy identity or replay |
| Collector and recorder | Request identity, subgoal schedule, first done, attribution, frozen inputs | How the services move weights |
| Learners | Rescore the same actions and tokens; build separate objectives | Which model pair is live |
| Joint runner and ledger | Admit one pair, close rollout, update, verify publication, commit or restore | Service-specific transport |

The first profile uses a fixed schedule, not replanning at every chunk. A
subgoal boundary is not an episode boundary. The planner receives credit for
the plan; the executor receives credit for chunks. A correct record can still
describe a policy that ignores its subgoals. Compare task-only, correct and
swapped subgoal conditioning before attributing gains to planning.

## Implementation scope

The archive includes the collector, its interfaces, record schema, replay,
loss construction and ledger dependencies. The full integration connects
`JointRunner._collect` to `collect`, and learner-side `NativeWorkerBatches.score`
to `pack_openpi_executor_batch` for native rescoring. Those hardware-facing
components are outside this CPU slice. The independent regression should use
the record API, not mock the worker scheduler or install a serving stack.

The deployment can separate services and learners across hosts. Placement
does not change the identity contract: rank numbers alone cannot identify a
policy. Successful transport is not proof of weight equality, and an HTTP
success is not proof of paired publication. See [the state transitions](DESIGN.md#publication-and-restart).
