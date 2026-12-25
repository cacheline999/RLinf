# RLinf RFC #1960 · M3 Recipe B — trajectory and replay review

This is a standalone CPU slice of the joint runner, not a training release.
It preserves the RLinf source paths. Use a clean directory, **not** a checkout
with another `rlinf` package installed. Python 3.11 and pytest are sufficient.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install pytest==8.4.2
python -m pytest -q tests/unit_tests/test_recipe_b_mid_chunk.py
python -m pytest -q tests/unit_tests
```

The lightweight recorder test also runs without pytest:
`python3.11 tests/unit_tests/test_recipe_b_trajectory.py -v`.

## Where to attach an independent regression

1. Add a sibling of [test_recipe_b_mid_chunk.py](tests/unit_tests/test_recipe_b_mid_chunk.py).
   Use your own expected values. [grid_case](tests/unit_tests/recipe_b_golden.py#L363)
   builds a record, ledger and frozen scorers; `make_record` accepts custom transitions.
2. [collect](rlinf/workers/rollout/recipe_b_collect.py#L490) drives the service and
   environment interfaces. For a CPU test without services, call
   [TrajectoryRecorder.record_chunk](rlinf/data/schema/recipe_b_trajectory.py#L230)
   and `seal()` directly. See [the two-subgoal fixture](tests/unit_tests/test_recipe_b_trajectory.py#L204).
3. [replay_executor_chunk](rlinf/data/schema/recipe_b_trajectory.py#L422) is the
   conditioning callback. [replay_record](rlinf/data/schema/recipe_b_update.py#L222)
   additionally checks the policy pair and scores the saved trace. Use this second
   entry point for version assertions. Neither path calls a new planner.

[Architecture](ARCHITECTURE.md) · [Detailed design and worked example](DESIGN.md)

The test fixture calls the real recorder and replay functions with synthetic
inputs. It does not run the distributed collector, simulator, GPU services,
native learner or publication workflow. Please keep independent tests separate
from the fixture so a bug in its expected values cannot hide a regression.
