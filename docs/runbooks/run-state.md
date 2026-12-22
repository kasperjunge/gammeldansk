# Run state on Hugging Face, and the board

How a long run keeps its state on the HF Hub, how the lease stops two
workers from training at once, what is kept, and how the board on the
Mac gets its data. Checked on 2026-12-21.

## One private repo per run

A run with `[store] kind = "hf"` lives in `Juunge/gd-run-<name>` (or
`[store] repo`). One repo per run, because the lease's compare-and-swap
uses the commit `parent_commit` check, which is repo wide. In a shared
repo, every commit from one run would fail the lease writes of the
others. Retention and deletion are per repo too.

| Path | What |
|---|---|
| `run.json` | Config and recipe hash, written once |
| `lease.json` | The lease. Its version is the head commit |
| `slots.json` | Step, score and SHA-256 of latest and best |
| `checkpoints/latest/`, `checkpoints/best/` | `model.safetensors`, `meta.json` |
| `records/<session>/metrics-NNNN.jsonl` | Training and validation rows |
| `records/<session>/samples-NNNN.jsonl` | Generated text per check |
| `records/<session>/ledger-NNNN.jsonl` | One ledger record per segment |
| `records/<session>/health.jsonl` | The last 200 health lines (Mac only) |
| `code/` | The wheel and config cloud workers install |
| `eval/step-NNNNNN.json` | Checkpoint evals from `gd eval`, written without the lease ([release-and-eval.md](release-and-eval.md)) |

A session is one worker start: `<UTC time>-<provider>-<random>`. A
records part closes at about 1 MB and the next one starts.

## Lease

- Read: head commit, then `lease.json` at that commit.
- Write: `create_commit(parent_commit=<head read>)`. A stale parent gets
  HTTP 412, so of two writers racing from the same head exactly one wins.
- Every other worker write (checkpoints, records) is fenced: it checks
  the lease at head still carries its token and commits with that head
  as parent. A worker that lost its lease gets `LeaseLost`, not a write.
- Heartbeats retry a failed write up to three times, re-reading the lease
  each time, so a handover request landing between read and write
  doesn't look like a lost lease.
- Records ride along with heartbeats and checkpoint commits. A heartbeat
  is one commit, so keep `heartbeat_seconds` at 60 or more for real
  runs. At 5 s (the tiny test) each commit costs about a second of
  training time.
- Cloud workers hold a 300 s lease, so a dead session frees the run
  within five minutes ([providers.md](providers.md), Lease timing).

Race test (`uv run pytest -m hub -s tests/test_hf_hub.py`, against a
throwaway private repo that the test deletes): two threads read the same
head, then write at once. Four rounds of raw `write_lease` and one round
of `acquire()`: one winner every time. The loser's commit was refused
(the hub answers 412 to a stale parent).

## Handover

A challenger writes its name into `yield_to` of the live lease. The
holder sees it at its next heartbeat, saves a final checkpoint, and
releases. The challenger (started with `--wait-lease S`) polls and
acquires the free lease. `yield_to = "stop"` stops the holder with no
successor. This is how the Mac yields to a faster provider, and how
`stop` works on Kaggle and Colab.

## Checkpoints, verification and retention

- The worker stages a checkpoint in `runs/<name>/scratch/` and checks it
  by reading it back.
- The weights are uploaded first (`preupload_lfs_files`), then one
  fenced commit adds them to `checkpoints/latest/` (and `best/` if its
  validation loss is the best so far) with `slots.json`. A worker thread
  keeps heartbeating during evaluation and the upload.
- If the lease expired meanwhile but still carries the worker's token,
  the next heartbeat renews it (CAS on the unchanged lease). If another
  worker took it, the fenced commit fails and the old worker stops
  without writing.
- Verification on the hub, at that commit: LFS SHA-256 and size of
  `model.safetensors`, and the exact bytes of `meta.json` and
  `slots.json`. Only then is the local copy deleted.
- Retention, right after: list every LFS object the repo stores,
  history included (`list_lfs_files`). Keep those head references
  (latest, best, code). If anything else is stored, squash the history
  (`super_squash_history`) and permanently delete the rest
  (`permanently_delete_lfs_files`). Squashing alone frees nothing; the
  delete does.
- So the hub holds at most two checkpoints, plus small text files. In the
  test, three checkpoints in a row left 2 LFS objects and none
  unreferenced. After the handover run: 1 object (latest was also best).

Local disk: a worker holds at most one checkpoint. A resume downloads to
`runs/<name>/cache-ckpt/`, loads it, and evicts it before training.

## Board

- Workers on hub runs write no local TensorBoard events. Their metrics go
  to `records/` wherever they run.
- `uv run gd board sync` pulls every `Juunge/gd-run-*` repo into
  `runs/board/<run>/`: one TensorBoard run per training run. Only new
  lines are written (state in `runs/board/.sync/<run>.json`). A session
  that resumes from an earlier step marks a restart, so the orphaned
  points drop out. To rebuild a run, delete its folder and state file.
- Charts, in board order: `1 loss` (validation bits per byte,
  validation loss overall, training loss, validation loss per genre),
  `2 training` (learning rate), `3 progress` (percent done, tokens per
  second), `4 provider` (1 mac, 2 kaggle, 3 colab, plus the name as text
  on each change), `5 checkpoint eval`, samples. TensorBoard sorts by
  tag name, so the leading numbers in `monitor/port.py` set the order.
  Renaming a tag needs a rebuild of each run (below), or the old names
  stay as extra groups.
- `uv run gd board serve` runs TensorBoard on 127.0.0.1:6006 and syncs
  every 300 s. It answers only requests whose `Tailscale-User-Login`
  header equals `GD_LOGIN` (403 otherwise), as the old homerepo server
  did.
- launchd: `GD_LOGIN=<owner's Tailscale login> uv run gd board install`
  writes `~/Library/LaunchAgents/tech.gammeldansk.board.plist`
  (KeepAlive) and starts it. Logs: `runs/board/.logs/`.
- Tailscale serve maps `https://kaspers-mac-mini.tail3c80d1.ts.net:8445`
  to `127.0.0.1:6006`. That mapping is unchanged.

## Dashboard

- `uv run gd dashboard serve` serves one status page on 127.0.0.1:6007:
  per run the verdict, the provider that trains, progress and time left,
  validation bits per byte and loss, speed, checkpoint, heartbeat,
  providers, recent notifications and copyable commands; for the Mac its
  free disk, memory pressure, thermal state, swap, GPU, local checkpoint
  files and `tech.gammeldansk.*` launchd jobs.
- It runs `gd status` for every `Juunge/gd-run-*` repo (minus the board's
  `.hidden`) every 60 s (`--refresh`). It only reads: it starts, stops
  or writes nothing. `gd dashboard once` prints the same data as JSON.
- Same owner check as the board: only `GD_LOGIN` gets in.
- launchd: `GD_LOGIN=<login> uv run gd dashboard install` writes
  `tech.gammeldansk.dashboard` (KeepAlive). Logs: `runs/dashboard/`.
- Tailscale serve maps `https://kaspers-mac-mini.tail3c80d1.ts.net:8446`
  to `127.0.0.1:6007`. The page links to the board on port 8445.

The old job `dk.gammeldansk.tensorboard` (homerepo
`gd_tensorboard.py`) was unloaded and its plist deleted on 2026-12-21.
The URL answered 200 with the new server, and 403 without the header or
with another login.

## Tokenizer

The pinned 32K tokenizer is in its own private repo,
`Juunge/gammeldansk-tokenizer@d548e5a435a6769a833de2e842fceeb463b4a068`,
SHA-256 `1906dfb1…9017573`, copied from
`Juunge/gammeldansk-350m@23f68864`. Nothing reads the 350m repo now. The
recipe hash counts the tokenizer by its SHA-256 only, so moving it again
doesn't break resume.
