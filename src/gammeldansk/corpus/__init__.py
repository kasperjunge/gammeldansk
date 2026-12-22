"""The corpus pipeline: plain steps over HF-backed artifacts.

    fetch sources -> raw corpus -> passages -> dedup -> publish a dataset revision

- `store`: the private bucket, located and verified through a pinned catalog.
- `manifest`: the record each step writes next to its outputs.
- `sources`: fetchers for originals (direct downloads and the KB Labs export).
- `build`: the raw corpus and the rebuilt KB Labs newspaper layer.
- `passages`: KB newspaper segments to release passages (no filtering).
- `rows`: the release column set and writer.
- `dedup`: the 5-gram near-copy rule and the ENO overlap (`dedup.overlap`).
- `publish`: upload a release folder as a new dataset revision.

The training side depends only on the published dataset revision.
"""
