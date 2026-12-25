"""Local CPU reference ledger for paired checkpoint publication and admission."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import asdict, dataclass
from json import dumps, loads
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Mapping

from .recipe_b_record import digest, identity, require, scoped_id
from .recipe_b_trajectory import (
    Attempt,
    BehaviorBundle,
    RecordError,
    VersionReportError,
)


@dataclass(frozen=True)
class ActorState:
    model: object
    optimizer: object
    rng: object
    sampling: object


@dataclass(frozen=True)
class Checkpoint:
    step: int
    bundle: BehaviorBundle
    planner: ActorState
    executor: ActorState

    @property
    def checksum(self) -> str:
        return digest(asdict(self))


@dataclass(frozen=True)
class Replica:
    version: str
    model_digest: str
    probe_ok: bool


@dataclass(frozen=True)
class ActionBatch:
    sequence: int
    attempt: Attempt
    checkpoint: str
    width: int
    chunks: tuple[tuple[str, int], ...]


class RecoveryLedger:
    def __init__(self, path: str, expected_ranks: Mapping[str, frozenset[int]]):
        self._init_session(expected_ranks)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS fence (singleton INTEGER PRIMARY KEY, generation INTEGER);
            INSERT OR IGNORE INTO fence VALUES (1, 0);
            CREATE TABLE IF NOT EXISTS candidates (
                digest TEXT PRIMARY KEY, payload TEXT NOT NULL, generation INTEGER
            );
            CREATE TABLE IF NOT EXISTS commits (step INTEGER PRIMARY KEY, digest TEXT UNIQUE NOT NULL);
            """
        )

    def _init_session(self, expected_ranks: Mapping[str, frozenset[int]]) -> None:
        require(
            expected_ranks.keys() == {"planner", "executor"}
            and all(expected_ranks.values()),
            "expected ranks must be declared for both services",
        )
        self.expected_ranks = {
            name: frozenset(ranks) for name, ranks in expected_ranks.items()
        }
        self.generation = None
        self._open_digest = None
        self._active: Attempt | None = None
        self._last_attempt = -1
        self.discarded: dict[Attempt, str] = {}

    def close(self) -> None:
        self.db.close()

    def seed(self, checkpoint: Checkpoint) -> None:
        require(checkpoint.step == 0, "expected initial checkpoint")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            require(not self.commits(), "initial checkpoint already committed")
            at_rest = self._store(checkpoint)
            self.db.execute("INSERT INTO commits VALUES (?, ?)", (0, at_rest))

    def recover(self) -> Checkpoint:
        self.close_gate()
        with self.db:
            self.db.execute("UPDATE fence SET generation = generation + 1")
            checkpoint = self.head()
            generation = self._current_generation()
        self.generation = generation
        self._last_attempt = -1
        return checkpoint

    def close_gate(self) -> None:
        self._open_digest = None
        if self._active is not None:
            self.discard_attempt(self._active, "dispatch closed")

    def _current_generation(self) -> int:
        return self.db.execute("SELECT generation FROM fence").fetchone()[0]

    def _check_writer(self) -> None:
        require(
            self.generation == self._current_generation(), "stale writer generation"
        )

    def _store(self, checkpoint: Checkpoint) -> str:
        payload = self._checkpoint_payload(checkpoint)
        checksum = digest(payload)
        self.db.execute(
            "INSERT INTO candidates VALUES (?, ?, ?) "
            "ON CONFLICT(digest) DO UPDATE SET generation = excluded.generation",
            (
                checksum,
                dumps(payload, sort_keys=True, allow_nan=False),
                self.generation,
            ),
        )
        return checksum

    @staticmethod
    def _checkpoint_payload(checkpoint: Checkpoint) -> dict:
        require(
            all(
                map(
                    identity,
                    (
                        checkpoint.bundle.bundle_id,
                        checkpoint.bundle.P,
                        checkpoint.bundle.E,
                    ),
                )
            ),
            "missing checkpoint identity",
        )
        return asdict(checkpoint)

    def load(self, checksum: str) -> Checkpoint:
        row = self.db.execute(
            "SELECT payload FROM candidates WHERE digest = ?", (checksum,)
        ).fetchone()
        require(row is not None, "missing checkpoint payload")
        return self._decode_checkpoint(loads(row[0]), checksum)

    @staticmethod
    def _decode_checkpoint(payload: dict, checksum: str) -> Checkpoint:
        require(digest(payload) == checksum, "checkpoint digest mismatch")
        return Checkpoint(
            payload["step"],
            BehaviorBundle(**payload["bundle"]),
            ActorState(**payload["planner"]),
            ActorState(**payload["executor"]),
        )

    def commits(self) -> tuple[tuple[int, str], ...]:
        return tuple(self.db.execute("SELECT step, digest FROM commits ORDER BY step"))

    def head(self) -> Checkpoint:
        rows = self.commits()
        require(bool(rows), "missing committed checkpoint")
        step, checksum = rows[-1]
        checkpoint = self.load(checksum)
        require(checkpoint.step == step, "checkpoint step mismatch")
        return checkpoint

    def stage(self, checkpoint: Checkpoint) -> str:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check_writer()
            require(self._open_digest is None, "publication requires closed gate")
            require(
                checkpoint.step == self.head().step + 1, "not the next logical step"
            )
            return self._store(checkpoint)

    def verify_replicas(
        self, checkpoint: Checkpoint, reports: Mapping[str, Mapping[int, Replica]]
    ) -> None:
        require(reports.keys() == self.expected_ranks.keys(), "missing service reports")
        for service, version, actor in (
            ("planner", checkpoint.bundle.P, checkpoint.planner),
            ("executor", checkpoint.bundle.E, checkpoint.executor),
        ):
            require(
                reports[service].keys() == self.expected_ranks[service],
                "missing or extra replica",
            )
            expected = Replica(version, digest(actor.model), True)
            require(
                all(row == expected for row in reports[service].values()),
                "replica version, weights or probe mismatch",
            )

    def commit(
        self, checksum: str, reports: Mapping[str, Mapping[int, Replica]]
    ) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check_writer()
            require(self._open_digest is None, "publication requires closed gate")
            checkpoint = self.load(checksum)
            require(
                checkpoint.step == self.head().step + 1, "not the next logical step"
            )
            owner = self.db.execute(
                "SELECT generation FROM candidates WHERE digest = ?", (checksum,)
            ).fetchone()[0]
            require(
                owner == self.generation, "candidate belongs to a fenced generation"
            )
            self.verify_replicas(checkpoint, reports)
            self.db.execute(
                "INSERT INTO commits VALUES (?, ?)", (checkpoint.step, checksum)
            )

    def open_gate(self, reports: Mapping[str, Mapping[int, Replica]]) -> None:
        self.close_gate()
        self._check_writer()
        checkpoint = self.head()
        self.verify_replicas(checkpoint, reports)
        self._open_digest = checkpoint.checksum

    def start(self, attempt_id: int) -> Attempt:
        self._check_writer()
        require(self._open_digest == self.head().checksum, "dispatch gate closed")
        require(
            self._active is None
            and type(attempt_id) is int
            and attempt_id > self._last_attempt,
            "requires a fresh attempt",
        )
        attempt = Attempt(self.generation, attempt_id)
        self._active = attempt
        self._last_attempt = attempt_id
        return attempt

    def behavior_bundle(self, attempt: Attempt) -> BehaviorBundle:
        checkpoint = self.head()
        if (
            attempt != self._active
            or attempt in self.discarded
            or self.generation != self._current_generation()
            or self._open_digest != checkpoint.checksum
        ):
            raise VersionReportError("attempt is fenced or dispatch gate closed")
        return checkpoint.bundle

    def reserve_action_batch(
        self, attempt: Attempt, width: int, chunks: Mapping[str, int]
    ) -> int | None:
        """The local SQLite reference uses the in-memory action journal."""
        return None

    def confirm_action_batch(
        self, attempt: Attempt, sequence: int | None, counts: Mapping[str, int]
    ) -> None:
        """The local SQLite reference uses the in-memory action journal."""

    def require_action_admission(self, attempt: Attempt, sequence: int | None) -> None:
        self.behavior_bundle(attempt)

    def discard_attempt(self, attempt: Attempt, reason: str) -> None:
        self.discarded.setdefault(attempt, reason)
        if attempt == self._active:
            self._active = None


@dataclass(frozen=True)
class _JournalView:
    sequence: int
    previous: str | None
    generation: int
    commits: tuple[str, ...]
    staged: tuple[str, ...]


class CPFSRecoveryLedger(RecoveryLedger):
    """Publish immutable records through an exclusive hard link on CPFS."""

    def __init__(self, path: str, expected_ranks: Mapping[str, frozenset[int]]):
        self._init_session(expected_ranks)
        self.path = Path(path)
        self.path.mkdir(exist_ok=True, mode=0o700)
        self._sync_directory(self.path.parent)
        self._view = _JournalView(0, None, 0, (), ())
        self._pending_actions: dict[int, ActionBatch] = {}
        self._active_action: int | None = None
        self._episode_ordinals: dict[str, int] = {}

    def close(self) -> None:
        self.close_gate()

    @staticmethod
    def _sync_directory(path: Path) -> None:
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _publish(self, path: Path, payload: dict) -> bool:
        with NamedTemporaryFile(mode="w", dir=self.path, encoding="utf-8") as pending:
            pending.write(dumps(payload, sort_keys=True, allow_nan=False))
            pending.flush()
            os.fsync(pending.fileno())
            try:
                os.link(pending.name, path)
            except FileExistsError:
                return False
            self._sync_directory(self.path)
            return True

    def _journal_path(self, sequence: int) -> Path:
        return self.path / f"event.{sequence:010d}.json"

    def _checkpoint_path(self, checksum: str) -> Path:
        require(
            len(checksum) == 64
            and all(char in "0123456789abcdef" for char in checksum),
            "missing checkpoint payload",
        )
        return self.path / f"checkpoint.{checksum}.json"

    def _read_view(self) -> _JournalView:
        while True:
            view = self._view
            try:
                payload = loads(self._journal_path(view.sequence).read_bytes())
            except FileNotFoundError:
                return view
            require(
                payload["sequence"] == view.sequence
                and payload["previous"] == view.previous,
                "checkpoint journal sequence mismatch",
            )
            if "actions" in payload:
                require(
                    payload["generation"] == view.generation
                    and tuple(payload["commits"]) == view.commits
                    and tuple(payload["staged"]) == view.staged,
                    "action event changed checkpoint state",
                )
                self._read_action_event(view, payload["actions"])
            elif payload["generation"] != view.generation:
                self._active_action = None
                self._episode_ordinals.clear()
            self._view = _JournalView(
                view.sequence + 1,
                digest(payload),
                payload["generation"],
                tuple(payload["commits"]),
                tuple(payload["staged"]),
            )

    def _intent(self, view, attempt, width, chunks) -> ActionBatch:
        prefix = scoped_id(attempt, "")
        require(
            self._active_action is None
            and bool(view.commits)
            and type(attempt.attempt_id) is int
            and attempt.attempt_id >= 0
            and type(width) is int
            and width > 0
            and bool(chunks)
            and all(
                identity(episode)
                and episode.startswith(prefix)
                and len(episode) > len(prefix)
                and type(ordinal) is int
                and ordinal == self._episode_ordinals.get(episode, 0)
                for episode, ordinal in chunks.items()
            ),
            "invalid, repeated or overlapping action batch",
        )
        return ActionBatch(
            view.sequence,
            attempt,
            view.commits[-1],
            width,
            tuple(sorted(chunks.items())),
        )

    def _receipt(self, attempt, sequence, counts) -> ActionBatch:
        batch = self._pending_actions.get(sequence)
        require(
            batch is not None
            and sequence == self._active_action
            and attempt == batch.attempt
            and counts.keys() == {episode for episode, _ in batch.chunks}
            and all(
                type(count) is int and 1 <= count <= batch.width
                for count in counts.values()
            ),
            "invalid or stale durable action receipt",
        )
        return batch

    def _read_action_event(self, view, event) -> None:
        attempt = Attempt(view.generation, event["attempt_id"])
        if event["kind"] == "intent":
            batch = self._intent(view, attempt, event["width"], event["chunks"])
            self._pending_actions[batch.sequence] = batch
            self._active_action = batch.sequence
            self._episode_ordinals.update(
                (episode, ordinal + 1) for episode, ordinal in batch.chunks
            )
        else:
            require(event["kind"] == "receipt", "invalid durable action event")
            batch = self._receipt(attempt, event["intent_sequence"], event["counts"])
            del self._pending_actions[batch.sequence]
            self._active_action = None

    def _action_view(self, attempt: Attempt) -> _JournalView:
        view = self._read_view()
        if (
            attempt != self._active
            or attempt in self.discarded
            or self.generation != attempt.generation
            or view.generation != attempt.generation
            or not view.commits
            or self._open_digest != view.commits[-1]
        ):
            raise VersionReportError("attempt is fenced or dispatch gate closed")
        return view

    def _append_actions(self, view, event) -> bool:
        return self._append(
            view,
            generation=view.generation,
            commits=view.commits,
            staged=view.staged,
            actions=event,
        )

    def require_action_admission(self, attempt: Attempt, sequence: int | None) -> None:
        self._action_view(attempt)
        batch = self._pending_actions.get(sequence)
        if batch is None or batch.attempt != attempt or sequence != self._active_action:
            raise VersionReportError("physical action has no active batch intent")

    def reserve_action_batch(
        self, attempt: Attempt, width: int, chunks: Mapping[str, int]
    ) -> int:
        for _ in range(100):
            view = self._action_view(attempt)
            batch = self._intent(view, attempt, width, chunks)
            event = {
                "kind": "intent",
                "attempt_id": attempt.attempt_id,
                "width": batch.width,
                "chunks": dict(batch.chunks),
            }
            if self._append_actions(view, event):
                return batch.sequence
        raise RecordError("action intent journal contention")

    def confirm_action_batch(
        self, attempt: Attempt, sequence: int | None, counts: Mapping[str, int]
    ) -> None:
        for _ in range(100):
            view = self._action_view(attempt)
            self._receipt(attempt, sequence, counts)
            event = {
                "kind": "receipt",
                "attempt_id": attempt.attempt_id,
                "intent_sequence": sequence,
                "counts": dict(counts),
            }
            if self._append_actions(view, event):
                return
        raise RecordError("action receipt journal contention")

    def unacknowledged_action_batches(self) -> tuple[ActionBatch, ...]:
        """Outstanding intent ranges, including those fenced by recovery."""
        self._read_view()
        return tuple(self._pending_actions.values())

    def _append(
        self,
        view: _JournalView,
        *,
        generation: int,
        commits: tuple[str, ...],
        staged: tuple[str, ...],
        actions: dict | None = None,
    ) -> bool:
        payload = {
            "sequence": view.sequence,
            "previous": view.previous,
            "generation": generation,
            "commits": commits,
            "staged": staged,
        }
        if actions is not None:
            payload["actions"] = actions
        if self._publish(self._journal_path(view.sequence), payload):
            return True
        sleep(0.01)
        return False

    def _store(self, checkpoint: Checkpoint) -> str:
        payload = self._checkpoint_payload(checkpoint)
        checksum = digest(payload)
        if not self._publish(self._checkpoint_path(checksum), payload):
            self.load(checksum)
        return checksum

    def load(self, checksum: str) -> Checkpoint:
        try:
            payload = loads(self._checkpoint_path(checksum).read_bytes())
        except FileNotFoundError as error:
            raise RecordError("missing checkpoint payload") from error
        return self._decode_checkpoint(payload, checksum)

    def seed(self, checkpoint: Checkpoint) -> None:
        require(checkpoint.step == 0, "expected initial checkpoint")
        view = self._read_view()
        require(not view.commits, "initial checkpoint already committed")
        checksum = self._store(checkpoint)
        require(
            self._append(view, generation=0, commits=(checksum,), staged=()),
            "initial checkpoint already committed",
        )

    def _current_generation(self) -> int:
        return self._read_view().generation

    def commits(self) -> tuple[tuple[int, str], ...]:
        return tuple(enumerate(self._read_view().commits))

    def fork_committed(self, destination: Path, expected_head: str) -> None:
        """Start a separate journal with the exact committed lineage."""
        view = self._read_view()
        require(
            bool(view.commits)
            and view.commits[-1] == expected_head
            and not view.staged
            and self._active_action is None,
            "source ledger does not have the requested sealed head",
        )
        checkpoints = tuple(self.load(checksum) for checksum in view.commits)
        require(
            all(checkpoint.step == step for step, checkpoint in enumerate(checkpoints)),
            "checkpoint step mismatch",
        )
        destination.mkdir(mode=0o700)
        fork = CPFSRecoveryLedger(destination, self.expected_ranks)
        require(
            tuple(fork._store(checkpoint) for checkpoint in checkpoints)
            == view.commits,
            "forked checkpoint digest mismatch",
        )
        require(self._read_view() == view, "source ledger changed during fork")
        require(
            fork._append(fork._view, generation=0, commits=view.commits, staged=()),
            "forked ledger was already initialized",
        )

    def recover(self) -> Checkpoint:
        self.close_gate()
        for _ in range(100):
            view = self._read_view()
            require(bool(view.commits), "missing committed checkpoint")
            checkpoint = self.load(view.commits[-1])
            require(
                checkpoint.step == len(view.commits) - 1, "checkpoint step mismatch"
            )
            generation = view.generation + 1
            if self._append(
                view, generation=generation, commits=view.commits, staged=()
            ):
                self.generation = generation
                self._last_attempt = -1
                return checkpoint
        raise RecordError("checkpoint journal recovery contention")

    def _writer_view(self, checkpoint: Checkpoint) -> _JournalView:
        view = self._read_view()
        require(self.generation == view.generation, "stale writer generation")
        require(self._open_digest is None, "publication requires closed gate")
        require(
            self._active_action is None, "outstanding action batch requires recovery"
        )
        require(checkpoint.step == len(view.commits), "not the next logical step")
        return view

    def stage(self, checkpoint: Checkpoint) -> str:
        for _ in range(100):
            view = self._writer_view(checkpoint)
            checksum = self._store(checkpoint)
            staged = (
                view.staged if checksum in view.staged else (*view.staged, checksum)
            )
            if self._append(
                view,
                generation=view.generation,
                commits=view.commits,
                staged=staged,
            ):
                return checksum
        raise RecordError("checkpoint journal stage contention")

    def commit(
        self, checksum: str, reports: Mapping[str, Mapping[int, Replica]]
    ) -> None:
        for _ in range(100):
            require(
                self.generation == self._current_generation(), "stale writer generation"
            )
            checkpoint = self.load(checksum)
            view = self._writer_view(checkpoint)
            require(checksum in view.staged, "candidate belongs to a fenced generation")
            self.verify_replicas(checkpoint, reports)
            if self._append(
                view,
                generation=view.generation,
                commits=(*view.commits, checksum),
                staged=(),
            ):
                return
        raise RecordError("checkpoint journal commit contention")
