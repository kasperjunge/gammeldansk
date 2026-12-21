"""Lease: at most one worker trains a run.

A lease names its holder and expires unless refreshed by heartbeat.
Every write is a compare-and-swap against the version the writer last
read, so two workers can never both win. Stores implement LeaseStore.

Handover: a challenger (a worker on a faster provider, or the
orchestrator asking for a stop) writes its name into `yield_to` of the
live lease. The holder sees it at its next heartbeat, saves a final
checkpoint and releases. The challenger then acquires the free lease.
`yield_to = "stop"` asks the holder to stop with no successor.

Expiry: an expired lease is free to take, but until someone takes it,
it still carries its holder's token. The holder may renew it with a CAS
on that unchanged version (after a checkpoint upload that outlived the
lease, for example). A taker writes a new token, so the CAS of the old
holder then fails: never two holders.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, replace
from typing import Protocol


class LeaseLost(RuntimeError):
    """A fenced write found that its writer no longer holds the lease."""


@dataclass(frozen=True)
class Lease:
    holder: str
    token: str
    acquired_at: float
    heartbeat_at: float
    expires_at: float
    yield_to: str = ""

    def alive(self, now: float) -> bool:
        return now < self.expires_at

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Lease:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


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


def heartbeat(store: LeaseStore, lease: Lease, ttl: float, now: float,
              tries: int = 3) -> Lease | None:
    """Extend the lease. None means it was lost and training must stop.

    A lease that expired but still carries our token is renewed: nobody
    took it, and the CAS fails if someone does so meanwhile.

    A failed write is retried: another writer (a handover request, for
    example) may have changed the store without taking the lease.
    """
    for _ in range(tries):
        current, version = store.read_lease()
        if current is None or current.token != lease.token:
            return None
        renewed = replace(current, heartbeat_at=now, expires_at=now + ttl)
        if store.write_lease(renewed, version) is not None:
            return renewed
    return None


def release(store: LeaseStore, lease: Lease, tries: int = 3) -> bool:
    for _ in range(tries):
        current, version = store.read_lease()
        if current is None or current.token != lease.token:
            return False
        if store.write_lease(None, version) is not None:
            return True
    return False


STOP = "stop"


def request_handover(store: LeaseStore, requester: str, now: float) -> bool:
    """Ask the live holder to yield. True if the request is in place."""
    current, version = store.read_lease()
    if current is None or not current.alive(now) or current.holder == requester:
        return False
    if current.yield_to == requester:
        return True
    return store.write_lease(replace(current, yield_to=requester), version) is not None
