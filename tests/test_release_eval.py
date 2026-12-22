"""gd release and gd eval on a tiny model, CPU only, no network."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gammeldansk.core import checkpoint as ck
from gammeldansk.core import config
from gammeldansk.data.tokenizer import HFTokenizer
from gammeldansk.eval import checkpoint as ev
from gammeldansk.runs.local import LocalRunStore

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from gammeldansk.backends.torch import TorchBackend  # noqa: E402
from gammeldansk.model import release  # noqa: E402
from gammeldansk.model.hf import CausalLM, check_release  # noqa: E402

REPO = Path(__file__).parents[1]
TEXTS = [
    "Kjøbenhavn, den 14de Juni. Til Salg ved offentlig Auction i Gaarden.",
    "Kjære Broder! Dit Brev har jeg rigtig modtaget, og jeg takker dig.",
    "Elskede Christne! Naar vi i Dag ere forsamlede i Herrens Huus.",
    "§ 1. Enhver Huusfader er pligtig at holde sine Børn til Skolen.",
] * 20
GENRES = """
[[data.genres]]
name = "newspapers"
weight = 3
shards = ["15/early", "6/eno"]

[[data.genres]]
name = "books"
weight = 1
shards = ["6/memo", "7/adl"]
"""


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=320, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t.train_from_iterator(TEXTS, trainer)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    t.save(str(path))
    return HFTokenizer(path)


def tiny_config(tmp_path, tok, name="tiny-release"):
    body = f"""
name = "{name}"
seed = 7
[model]
vocab = {tok.vocab_size}
width = 64
depth = 2
heads = 2
kv_heads = 1
head_dim = 32
ff = 128
[data]
revision = "0ffde66b30c32aea0feb7954ad570849aa52387a"
context = 32
lanes = 2
docs_per_block = 4
shuffle_block = 16
[budget]
steps = 10
rows = 4
[store]
kind = "local"
{GENRES}"""
    path = tmp_path / f"{name}.toml"
    path.write_text(body)
    return path, config.load(path)


def trained(c, tok):
    """Tiny weights after a few real updates, from our training backend."""
    b = TorchBackend(c.model, c.optim, rows=4, context=32, device="cpu",
                     precision="fp32")
    b.init(c.seed)
    ids = np.concatenate([np.array(tok.encode(t) + [0], np.int64) for t in TEXTS[:8]])
    rows = np.stack([ids[i * 33 : i * 33 + 33] for i in range(4)])
    for _ in range(3):
        b.train_step(rows, 3e-3)
    return b, rows


def store_checkpoint(runs, c, b, step=5):
    store = LocalRunStore(runs, c.name)
    st = b.get_state()
    path = store.scratch_dir() / f"step-{step}"
    ck.save(ck.Checkpoint(st.weights, st.m, st.v,
                          {"step": step, "run": c.name, "targets": 640,
                           "val_loss": 5.0, "code": "abc123"}), path)
    store.put_checkpoint(path, step, 5.0)
    return store


def test_read_weights_skips_the_moments(tmp_path):
    rng = np.random.default_rng(0)
    w = {"model.a.weight": rng.standard_normal((32, 16), np.float32),
         "model.norm.weight": rng.standard_normal(16).astype(np.float32)}
    m = {k: rng.standard_normal(x.shape).astype(np.float32) for k, x in w.items()}
    ck.save(ck.Checkpoint(w, m, dict(m), {"step": 1}), tmp_path / "c")

    class Counting:
        def __init__(self, f):
            self.f, self.read_bytes = f, 0

        def seek(self, n):
            self.f.seek(n)

        def read(self, n):
            out = self.f.read(n)
            self.read_bytes += len(out)
            return out

        def readinto(self, b):
            n = self.f.readinto(b)
            self.read_bytes += n
            return n

    with open(tmp_path / "c" / ck.WEIGHTS, "rb") as f:
        counting = Counting(f)
        got = ck.read_weights(counting)
    assert got.keys() == w.keys()
    for k in w:
        np.testing.assert_array_equal(got[k], w[k])
        assert got[k].flags.writeable
    size = (tmp_path / "c" / ck.WEIGHTS).stat().st_size
    assert counting.read_bytes < size / 2


def test_release_loads_in_transformers_and_matches_our_model(tmp_path, tok):
    cfg, c = tiny_config(tmp_path, tok)
    b, rows = trained(c, tok)
    weights = b.get_state().weights
    meta = {"step": 5, "run": c.name, "targets": 640, "code": "abc123",
            "weights_sha256": "f" * 64}
    out = tmp_path / "release"
    check = release.build(c, weights, meta, out, tok, repo_id="Juunge/gd-test")
    assert check["model_class"] == "Qwen3ForCausalLM"
    assert check["max_logit_diff"] < 1e-4
    names = {p.name for p in out.iterdir()}
    assert {"config.json", "model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "README.md", "gammeldansk.json"} <= names
    assert json.loads((out / "config.json").read_text())["use_cache"] is True
    tok_cfg = json.loads((out / "tokenizer_config.json").read_text())
    assert tok_cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    from safetensors import safe_open

    with safe_open(out / "model.safetensors", "np") as f:
        assert not [k for k in f.keys() if k.startswith("optimizer.")]

    # Logits of the loaded folder against our training backend (torch, CPU).
    model = transformers.AutoModelForCausalLM.from_pretrained(out).eval()
    assert type(model).__name__ == "Qwen3ForCausalLM"
    with torch.no_grad():
        theirs = model(input_ids=torch.as_tensor(rows[:, :-1])).logits.numpy()
    ours = b.next_logits(rows[:, :-1], np.full(len(rows), rows.shape[1] - 2))
    np.testing.assert_allclose(ours, theirs[:, -1], atol=1e-4, rtol=1e-4)

    # It generates, and the tokenizer round-trips like ours.
    t = transformers.AutoTokenizer.from_pretrained(out)
    text = "Kjære Broder!"
    assert t(text).input_ids == tok.encode(text)
    ids = t(text, return_tensors="pt").input_ids
    gen = model.generate(ids, max_new_tokens=5, do_sample=False,
                         pad_token_id=t.pad_token_id)
    assert gen.shape[1] > ids.shape[1]

    card = (out / "README.md").read_text()
    for needle in ("Juunge/gd-test", "1666", "OCR", "instruction", "World view",
                   "AutoModelForCausalLM", "0ffde66", "newspapers | 75 %"):
        assert needle in card, needle
    with pytest.raises(FileExistsError):
        release.build(c, weights, meta, out, tok)


def test_release_check_catches_other_weights(tmp_path, tok):
    _, c = tiny_config(tmp_path, tok)
    b, _ = trained(c, tok)
    w = b.get_state().weights
    release.build(c, w, {"step": 1}, tmp_path / "r", tok)
    other = {k: x + 0.01 for k, x in w.items()}
    with pytest.raises(ValueError, match="logits differ"):
        check_release(tmp_path / "r", c.model, other, tok)
    bad = dict(w)
    bad.pop("model.norm.weight")
    with pytest.raises(ValueError, match="names differ"):
        release.check_weights(c, bad)


class FakeApi:
    def __init__(self, existing=None):
        self.repos = dict(existing or {})  # repo -> private
        self.calls = []

    def repo_exists(self, repo):
        return repo in self.repos

    def model_info(self, repo):
        return SimpleNamespace(private=self.repos[repo])

    def create_repo(self, repo, private):
        self.calls.append(("create", private))
        self.repos[repo] = private

    def upload_folder(self, repo_id, folder_path, commit_message):
        self.calls.append(("upload", self.repos[repo_id]))

    def update_repo_settings(self, repo, private):
        self.calls.append(("visibility", private))
        self.repos[repo] = private


def test_push_is_private_unless_public_is_explicit(tmp_path):
    api = FakeApi()
    release.push(tmp_path, "J/a", public=False, api=api, message="m")
    assert api.calls == [("create", True), ("upload", True)]
    api = FakeApi()
    release.push(tmp_path, "J/b", public=True, api=api, message="m")
    # Created private, filled, then opened.
    assert api.calls == [("create", True), ("upload", True), ("visibility", False)]
    with pytest.raises(PermissionError):
        release.push(tmp_path, "J/c", public=False, api=FakeApi({"J/c": False}),
                     message="m")


def test_card_for_main_run_names_period_and_sources():
    from gammeldansk.model import card

    c = config.load(REPO / "configs" / "main-100m.toml")
    text = card.render(c, {"step": 300, "targets": 39321600})
    assert "1666 to 1946" in text and "107.8M parameters" in text
    assert "# Gammeldansk 108M (main-100m, step 300)" in text
    assert text.count("Rigsdagstidende") == 1  # one entry per source
    assert "Salmonsens Konversationsleksikon" in text and "ENO" in text
    assert "—" not in text  # no em dashes


def test_prompts_file_is_valid():
    version, prompts = ev.load_prompts()
    assert version == "v1" and 10 <= len(prompts) <= 20
    assert len({p["genre"] for p in prompts}) >= 8


def test_eval_scores_and_continues_with_a_correct_cache(tmp_path, tok):
    _, c = tiny_config(tmp_path, tok)
    b, rows = trained(c, tok)
    lm = CausalLM(c.model, b.get_state().weights)
    labels = np.array([0, 1, 0, 1], np.uint8)
    r1 = ev.evaluate(lm, tok, rows=rows, labels=labels, genres=["newspapers", "books"],
                     byte_widths=tok.byte_widths(), new_tokens=12)
    r2 = ev.evaluate(lm, tok, rows=rows, labels=labels, genres=["newspapers", "books"],
                     new_tokens=12)
    assert len(r1["samples"]) == len(ev.load_prompts()[1])
    assert r1["samples"] == r2["samples"]  # fixed seed: reproducible
    expected = float(b.row_losses(rows).mean())
    assert r1["validation"]["loss"] == pytest.approx(expected, rel=1e-5)
    assert set(r1["validation"]["genres"]) == {"newspapers", "books"}
    assert r1["validation"]["bpb"] > 0 and "bpb" not in r2["validation"]

    # Greedy with the KV cache equals greedy by full recomputation.
    prompt = ev.load_prompts()[1][0]
    ids = tok.encode(prompt["text"])
    made = []
    for _ in range(12):
        nxt = int(np.argmax(lm.logits(np.array([ids + made]))[0, -1]))
        if nxt == tok.eos_id:
            break
        made.append(nxt)
    assert r1["samples"][0]["greedy"] == tok.decode(made)
    assert "Validation loss" in ev.markdown(r1)


def test_local_store_evals_and_weights(tmp_path, tok):
    _, c = tiny_config(tmp_path, tok)
    b, _ = trained(c, tok)
    store = store_checkpoint(tmp_path / "runs", c, b)
    weights, meta = store.fetch_weights(store.latest_checkpoint())
    assert meta["step"] == 5 and weights.keys() == b.get_state().weights.keys()
    lm = CausalLM(c.model)  # random init, then loaded in place
    arrays = lm.arrays()
    store.fetch_weights(store.latest_checkpoint(), into=arrays)
    for k, x in weights.items():
        np.testing.assert_array_equal(arrays[k], x)
    ids = np.array([[1, 2, 3, 4]])
    np.testing.assert_allclose(lm.logits(ids), CausalLM(c.model, weights).logits(ids),
                               atol=1e-6)
    with pytest.raises(ValueError):
        store.fetch_weights(store.latest_checkpoint(),
                            into={k: x for k, x in arrays.items()
                                  if k != "model.norm.weight"})
    assert store.eval_steps() == [] and store.read_eval(5) is None
    store.put_eval(5, {"validation": {"loss": 1.0}})
    store.put_eval(10, {"validation": {"loss": 0.9}})
    assert store.eval_steps() == [5, 10]
    assert store.read_eval(10) == {"validation": {"loss": 0.9}}


def test_gd_eval_and_release_commands_on_a_local_run(tmp_path, tok, monkeypatch):
    from gammeldansk import cli
    from gammeldansk.data import hf_parquet, panel, tokenizer

    cfg, c = tiny_config(tmp_path, tok)
    b, rows = trained(c, tok)
    runs = tmp_path / "runs"
    store_checkpoint(runs, c, b)
    windows = np.resize(rows.reshape(-1), 2 * 1025).astype(np.int32)
    monkeypatch.setattr(tokenizer, "from_hub", lambda *a: tok)
    monkeypatch.setattr(hf_parquet, "HfParquetSource", lambda *a: None)
    monkeypatch.setattr(panel, "build", lambda source, t, d, n, cache_dir=None: (
        windows.reshape(2, 1025)[:n], np.array([0, 1], np.uint8)[:n]))

    assert cli.main(["eval", "--run", str(cfg), "--runs-dir", str(runs),
                     "--windows", "2", "--new-tokens", "6", "--threads", "1",
                     "--ignore-pressure"]) == 0
    store = LocalRunStore(runs, c.name)
    assert store.eval_steps() == [5]
    result = store.read_eval(5)
    assert result["step"] == 5 and result["device"] == "cpu"
    assert result["validation"]["rows"] == 2 * 1024 // 32
    assert result["peak_rss_gib"] > 0 and result["seconds"]["total"] >= 0
    assert any((store.root / "board").iterdir())
    # A second run skips the evaluated step.
    assert cli.main(["eval", "--run", str(cfg), "--runs-dir", str(runs)]) == 0

    out = tmp_path / "rel"
    with pytest.raises(SystemExit):
        cli.main(["release", "--run", str(cfg), "--runs-dir", str(runs),
                  "--out", str(out), "--public"])
    assert cli.main(["release", "--run", str(cfg), "--runs-dir", str(runs),
                     "--out", str(out)]) == 0
    assert "## Evaluation" in (out / "README.md").read_text()
    meta = json.loads((out / "gammeldansk.json").read_text())
    assert meta["step"] == 5 and meta["run"] == c.name


def test_eval_trigger_launches_once_per_interval():
    from gammeldansk.compute.eval_trigger import EvalTrigger

    procs = []

    class Proc:
        done = False

        def poll(self):
            return 0 if self.done else None

    def launch():
        procs.append(Proc())
        return procs[-1]

    state = {}
    t = EvalTrigger(100, launch, state)
    assert not t.check(None) and not t.check(50)
    assert t.check(300) and state["eval_launched"] == 300
    assert not t.check(400)  # the first is still running
    procs[-1].done = True
    assert not t.check(399) and t.check(400)
    assert not EvalTrigger(0, launch, {}).check(1000)


def test_board_sync_writes_eval_results(tmp_path):
    pytest.importorskip("tensorboard")
    from huggingface_hub.errors import EntryNotFoundError
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    from gammeldansk.monitor.board_sync import RunSync
    from gammeldansk.monitor.port import EVAL_LOSS, EVAL_SAMPLES

    result = {"time": "2026-12-22T10:00:00+00:00", "step": 300,
              "validation": {"loss": 5.1, "bpb": 1.9, "rows": 128},
              "prompts": {"version": "v1"},
              "samples": [{"prompt": "Til Salg", "greedy": "a", "sampled": "b"}]}

    class Api:
        def list_repo_tree(self, repo, path_in_repo, recursive=False):
            if path_in_repo != "eval":
                raise EntryNotFoundError("none")
            return [SimpleNamespace(path="eval/step-000300.json", blob_id="x")]

        def hf_hub_download(self, repo, path, local_dir):
            p = Path(local_dir) / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(result))
            return str(p)

    sync = RunSync("Juunge/gd-run-t", tmp_path, Api())
    assert sync.sync() == 1
    assert sync.sync() == 0  # seen
    sync.close()
    acc = EventAccumulator(str(tmp_path / "t"))
    acc.Reload()
    assert [e.step for e in acc.Scalars(EVAL_LOSS)] == [300]
    assert EVAL_SAMPLES in acc.Tags()["tensors"]
