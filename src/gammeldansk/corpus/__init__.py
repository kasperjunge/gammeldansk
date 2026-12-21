"""The corpus pipeline: plain steps over HF-backed artifacts.

    fetch sources -> raw corpus -> filters -> dedup -> publish a dataset revision

- `store`: the private bucket, located and verified through a pinned catalog.
- `manifest`: the record each step writes next to its outputs.
- `sources`: fetchers for originals (direct downloads and the KB Labs export).
- `build`: the raw corpus and the rebuilt KB Labs newspaper layer.
- `filters`: the press criteria and the screening rules.
- `dedup`: the 5-gram near-copy rule.
- `publish`: upload a release folder as a new dataset revision.

The training side depends only on the published dataset revision.
"""
