import json

from gammeldansk.core import lease as L
from gammeldansk.core.ledger import LedgerRecord


class MemoryStore:
    def __init__(self):
        self.value, self.version = None, 0

    def read_lease(self):
        return self.value, str(self.version)

    def write_lease(self, lease, expected):
        if expected != str(self.version):
            return None
        self.value, self.version = lease, self.version + 1
        return str(self.version)


def test_one_holder_at_a_time():
    s = MemoryStore()
    a = L.acquire(s, "mac", 10, now=0)
    assert a and L.acquire(s, "kaggle", 10, now=5) is None
    b = L.acquire(s, "kaggle", 10, now=11)  # expired
    assert b and b.holder == "kaggle"
    assert L.heartbeat(s, a, 10, now=12) is None  # a lost it
    assert L.heartbeat(s, b, 10, now=12).expires_at == 22
    assert not L.release(s, a)
    assert L.release(s, b)
    assert s.value is None


def test_compare_and_swap_race():
    s = MemoryStore()
    _, seen = s.read_lease()
    winner = L.Lease("x", "t1", 0, 0, 10)
    assert s.write_lease(winner, seen)
    assert s.write_lease(L.Lease("y", "t2", 0, 0, 10), seen) is None
    assert s.value.holder == "x"


def test_expired_lease_renews_while_nobody_took_it():
    s = MemoryStore()
    a = L.acquire(s, "mac", 10, now=0)
    renewed = L.heartbeat(s, a, 10, now=25)  # a long upload outlived the lease
    assert renewed and renewed.token == a.token and renewed.expires_at == 35


def test_expired_lease_taken_by_another_cannot_heartbeat():
    s = MemoryStore()
    a = L.acquire(s, "mac", 10, now=0)
    b = L.acquire(s, "colab", 10, now=11)
    assert b and L.heartbeat(s, a, 10, now=12) is None
    assert s.value.token == b.token


def test_expired_renewal_races_a_taker_and_one_wins():
    """Both read the same expired lease; the CAS lets only one write."""
    s = MemoryStore()
    a = L.acquire(s, "mac", 10, now=0)
    _, seen = s.read_lease()
    b = L.acquire(s, "colab", 10, now=11)  # the taker writes first
    assert b
    from dataclasses import replace
    assert s.write_lease(replace(a, expires_at=21), seen) is None
    assert s.value.holder == "colab"


def test_ledger_round_trip():
    r = LedgerRecord("experiment", "r", "h", "abc", {"a": 1}, "mac", "mlx",
                     0, 10, "t0", "t1", "budget", {"val_loss": 3.2})
    assert LedgerRecord.from_json(r.to_json()) == r
    assert json.loads(r.to_json())["kind"] == "experiment"


def test_same_holder_takes_over_after_crash():
    s = MemoryStore()
    a = L.acquire(s, "mac:mini", 60, now=0)
    b = L.acquire(s, "mac:mini", 60, now=5)
    assert b and b.token != a.token
    assert L.heartbeat(s, a, 60, now=6) is None


def test_handover_request():
    s = MemoryStore()
    a = L.acquire(s, "mac:host", 10, now=0)
    assert L.request_handover(s, "kaggle:x", now=1)
    assert L.request_handover(s, "kaggle:x", now=1)  # idempotent
    renewed = L.heartbeat(s, a, 10, now=2)
    assert renewed.yield_to == "kaggle:x"  # the holder sees it
    assert L.acquire(s, "kaggle:x", 10, now=3) is None  # still held
    assert L.release(s, renewed)
    b = L.acquire(s, "kaggle:x", 10, now=4)
    assert b and b.yield_to == ""
    assert not L.request_handover(s, "kaggle:x", now=5)  # own lease


def test_old_lease_dict_loads():
    d = {"holder": "h", "token": "t", "acquired_at": 0, "heartbeat_at": 0,
         "expires_at": 1}
    assert L.Lease.from_dict(d).yield_to == ""
