"""Lease: at most one worker trains a run.

A lease names its holder and expires unless refreshed by heartbeat.
Every write is a compare-and-swap against the version the writer last
read, so two workers can never both win. Stores implement LeaseStore.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, replace
from typing import Protocol


@dataclass(frozen=True)
class Lease:
    holder: str
    token: str
    acquired_at: float
    heartbeat_at: float
    expires_at: float

    def alive(self, now: float) -> bool:
        return now < self.expires_at

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Lease:
        return cls(**d)


class LeaseStore(Protocol):
    def read_lease(self) -> tuple[Lease | None, str | None]:
        """The current lease (None if free) and its version."""
        ...

    def write_lease(self, lease: Lease | None, expected: str | None) -> str | None:
        """Write if the stored version still equals `expected`.

        Returns the new version, or None if another writer got there first.
        Writing None frees the lease.
        """
        ...


def acquire(store: LeaseStore, holder: str, ttl: float, now: float) -> Lease | None:
    """Take a free or expired lease.

    A holder may also take over its own live lease. Use this only with a
    holder name that is unique per machine and a machine-wide lock, so the
    previous process is known to be dead (for example after a crash).
    """
    current, version = store.read_lease()
    if current is not None and current.alive(now) and current.holder != holder:
        return None
    lease = Lease(holder, uuid.uuid4().hex, now, now, now + ttl)
    return lease if store.write_lease(lease, version) is not None else None


def heartbeat(store: LeaseStore, lease: Lease, ttl: float, now: float) -> Lease | None:
    """Extend the lease. None means it was lost and training must stop."""
    current, version = store.read_lease()
    if current is None or current.token != lease.token or not current.alive(now):
        return None
    renewed = replace(current, heartbeat_at=now, expires_at=now + ttl)
    return renewed if store.write_lease(renewed, version) is not None else None


def release(store: LeaseStore, lease: Lease) -> bool:
    current, version = store.read_lease()
    if current is None or current.token != lease.token:
        return False
    return store.write_lease(None, version) is not None
