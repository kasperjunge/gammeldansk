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


def test_expired_lease_cannot_heartbeat():
    s = MemoryStore()
    a = L.acquire(s, "mac", 10, now=0)
    assert L.heartbeat(s, a, 10, now=10) is None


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
