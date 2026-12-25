"""In-memory request identity checks for the Recipe B CPU runner."""

from __future__ import annotations

from dataclasses import dataclass
from json import dumps, loads
from typing import Literal

from .recipe_b_record import digest, identity, require, scoped_id
from .recipe_b_trajectory import Attempt


@dataclass(frozen=True)
class Request:
    attempt: Attempt
    request_id: str
    server_instance_id: str
    content_hash: str


@dataclass(frozen=True)
class ResultStatus:
    request: Request
    status: Literal["pending", "completed", "expired"]
    result: object = None


class RequestJournal:
    """One logical run. Transport resends never register as new submissions."""

    def __init__(self, attempt: Attempt):
        self.attempt = attempt
        self._requests: dict[str, Request] = {}
        self._expired: set[str] = set()
        self._results: dict[str, str] = {}
        self._accepted: set[tuple[str, int]] = set()
        self._executed: set[tuple[Attempt, str, int, int]] = set()
        self._episode_owners: dict[str, Attempt] = {}
        self._unacknowledged: set[tuple[Attempt, str, int, int]] = set()
        self._unknown: set[tuple[Attempt, str, int, int]] = set()
        self._fenced_episodes: set[str] = set()

    def submit(self, request_id: str, instance: str, payload: object) -> Request:
        """Reserve a fresh request ID in the run for one logical sampling submission."""
        prefix = scoped_id(self.attempt, "")
        require(
            request_id.startswith(prefix)
            and len(request_id) > len(prefix)
            and identity(instance),
            "invalid new submission identity",
        )
        require(request_id not in self._requests, "new submission reused request ID")
        request = Request(self.attempt, request_id, instance, digest(payload))
        self._requests[request_id] = request
        return request

    def _lookup(self, request_id: str, instance: str) -> Request:
        request = self._requests.get(request_id)
        require(
            request is not None and request.server_instance_id == instance,
            "unknown request on server instance",
        )
        return request

    def query(self, request_id: str, instance: str) -> ResultStatus:
        """Read result status by (instance, request ID), with no new sampling."""
        request = self._lookup(request_id, instance)
        if request_id in self._expired:
            return ResultStatus(request, "expired")
        if request_id in self._results:
            return ResultStatus(request, "completed", loads(self._results[request_id]))
        return ResultStatus(request, "pending")

    def complete(self, request_id: str, instance: str, result: object) -> None:
        request = self._lookup(request_id, instance)
        require(
            request.attempt == self.attempt and request_id not in self._expired,
            "late result from fenced or expired request",
        )
        payload = dumps(result, sort_keys=True, allow_nan=False)
        require(
            self._results.setdefault(request_id, payload) == payload,
            "conflicting completed result",
        )

    def transport_retry(
        self, request_id: str, instance: str, payload: object
    ) -> ResultStatus:
        """Resend only via a server supporting dedup by (instance, ID, hash)."""
        request = self._lookup(request_id, instance)
        require(
            request.attempt == self.attempt and request_id not in self._expired,
            "expired or fenced request requires explicit recovery",
        )
        require(
            request.content_hash == digest(payload),
            "same request ID with different content hash",
        )
        return self.query(request_id, instance)

    def expire(self, request_id: str, instance: str) -> None:
        self._lookup(request_id, instance)
        self._expired.add(request_id)
        self._results.pop(request_id, None)

    def begin_recovery(self, attempt: Attempt) -> None:
        """Fence old responses before recovery submits a fresh sampling request."""
        require(
            attempt.generation >= self.attempt.generation
            and attempt.attempt_id > self.attempt.attempt_id,
            "resampling requires a new attempt",
        )
        self.attempt = attempt

    def dispatch_action(
        self, attempt: Attempt, episode_id: str, chunk_ordinal: int, action_slot: int
    ) -> tuple[Attempt, str, int, int]:
        self.claim_action(attempt, episode_id, chunk_ordinal, action_slot)
        key = (attempt, episode_id, chunk_ordinal, action_slot)
        self._unacknowledged.add(key)
        return key

    def acknowledge_action(self, key: tuple[Attempt, str, int, int]) -> None:
        require(
            key[0] == self.attempt and key in self._unacknowledged,
            "stale or duplicate action ACK",
        )
        self._unacknowledged.remove(key)

    def lose_episode(self, episode_id: str) -> None:
        """Fence the entire episode after env loss and retain ambiguous dispatches."""
        require(episode_id in self._episode_owners, "unknown episode")
        self._fenced_episodes.add(episode_id)
        for key in tuple(self._unacknowledged):
            if key[1] == episode_id:
                self._unacknowledged.remove(key)
                self._unknown.add(key)

    @property
    def unknown_actions(self) -> frozenset[tuple[Attempt, str, int, int]]:
        return frozenset(self._unknown)

    def accept_choice(self, request_id: str, instance: str, sample_index: int) -> None:
        request = self._lookup(request_id, instance)
        require(
            request.attempt == self.attempt and request_id not in self._expired,
            "late response from fenced or expired request",
        )
        require(request_id in self._results, "response has no completed result")
        require(
            type(sample_index) is int and sample_index >= 0,
            "invalid response choice index",
        )
        key = (request_id, sample_index)
        require(key not in self._accepted, "duplicate response choice")
        self._accepted.add(key)

    def claim_action(
        self, attempt: Attempt, episode_id: str, chunk_ordinal: int, action_slot: int
    ) -> None:
        """Fence and deduplicate dispatch independently of inference request IDs."""
        require(attempt == self.attempt, "fenced environment action")
        require(episode_id not in self._fenced_episodes, "fenced episode")
        require(
            identity(episode_id)
            and type(chunk_ordinal) is int
            and chunk_ordinal >= 0
            and type(action_slot) is int
            and action_slot >= 0,
            "invalid environment action identity",
        )
        require(
            self._episode_owners.setdefault(episode_id, attempt) == attempt,
            "new attempt must reset the episode identity",
        )
        key = (attempt, episode_id, chunk_ordinal, action_slot)
        require(key not in self._executed, "duplicate environment action")
        self._executed.add(key)
