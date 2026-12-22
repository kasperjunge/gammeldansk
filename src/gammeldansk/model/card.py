"""The model card (README.md) of a release, written for historians.

Built from the run config (model, dataset revision, genre weights), the
checkpoint's meta.json, model/sources.toml (what each shard is and its
years) and, if there is one, the checkpoint's `gd eval` result.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from ..core.config import RunConfig

SOURCES = Path(__file__).with_name("sources.toml")


def load_sources(path: str | Path = SOURCES) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def _millions(n: float) -> str:
    return f"{n / 1e9:.2f} billion" if n >= 1e9 else f"{n / 1e6:.0f} million"


def render(c: RunConfig, meta: dict, *, repo_id: str | None = None,
           sources: dict | None = None, evaluation: dict | None = None) -> str:
    sources = sources or load_sources()
    shards = sources["shards"]
    missing = [s for g in c.data.genres for s in g.shards if s not in shards]
    if missing:
        raise ValueError(f"model/sources.toml has no entry for {missing}")
    years = [y for g in c.data.genres for s in g.shards for y in shards[s]["years"]]
    first, last = min(years), max(years)
    total = sum(g.weight for g in c.data.genres)
    params = c.model.parameter_count()
    step, targets = int(meta["step"]), int(meta.get("targets", 0))
    name = (repo_id.rsplit("/", 1)[-1] if repo_id
            else f"Gammeldansk {params / 1e6:.0f}M ({c.name}, step {step})")
    repo_id = repo_id or "path/to/this/folder"
    lines = [
        "---",
        "language:",
        "- da",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "- historical",
        "- danish",
        "- digital-humanities",
        "- ocr",
        "---",
        "",
        f"# {name}",
        "",
        f"A small language model for historical Danish text, {first} to {last}, "
        "mostly from 18th and 19th century newspapers. It was trained from "
        "scratch on historical text only, so what it knows about language and the "
        "world comes from that period's printed sources.",
        "",
        "It is a base model: it continues text. Give it the opening of a "
        "newspaper notice, a letter or a sermon in the spelling of the time, and it "
        "writes on in that style. It does not answer questions or follow "
        "instructions.",
        "",
        f"- **Size:** {params / 1e6:.1f}M parameters, a Qwen3-style decoder "
        f"({c.model.depth} layers, width {c.model.width}), "
        f"{c.model.vocab:,} token vocabulary trained on historical Danish.",
        f"- **This release:** step {step:,} of training run `{c.name}`, after "
        f"{_millions(targets)} tokens.",
        f"- **Context:** trained on {c.data.context}-token windows.",
        "",
        "## Training text",
        "",
        f"Dataset revision `{c.data.revision[:7]}` of the Gammeldansk corpus "
        "(not public). Text was extracted from OCR and "
        "digital editions, deduplicated, and split by work into training, "
        "validation and test parts. The test part is held back for the final "
        "evaluation.",
        "",
        "Share of training by genre, and the sources behind each:",
        "",
        "| Genre | Share | Sources (years) |",
        "|---|---:|---|",
    ]
    for g in c.data.genres:
        spans: dict[str, list[int]] = {}  # one entry per source, years merged
        for s in g.shards:
            a, b = shards[s]["years"]
            span = spans.setdefault(shards[s]["what"], [a, b])
            span[:] = [min(span[0], a), max(span[1], b)]
        parts = [f"{what} ({a}-{b})"
                 for what, (a, b) in sorted(spans.items(), key=lambda x: x[1])]
        lines.append(f"| {g.name} | {100 * g.weight / total:.0f} % | "
                     + "; ".join(parts) + " |")
    if sources.get("revision") and sources["revision"] != c.data.revision:
        lines += ["", f"Note: the source years were read at revision "
                  f"`{sources['revision'][:7]}`, not at the run's revision."]
    lines += [
        "",
        "Most of the text is newspapers from 1750 to 1885. Books, encyclopedias, "
        "parliamentary debates and other genres make up the rest; some of those "
        "sources reach into the 1940s.",
        "",
        "## Intended use",
        "",
        "- Reading and continuing historical Danish: trying out how a phrase, "
        "notice or letter of the period might go on.",
        "- Scoring text: the model's loss on a passage says how typical it is of "
        "the period's print, which can flag OCR damage or unusual text.",
        "- A starting point for fine-tuning on tasks such as OCR correction or "
        "classification of historical documents.",
        "- Research on language change, and teaching.",
        "",
        "Generated text is not a source. It is a plausible imitation of period "
        "print, not a record of what anybody wrote or what happened.",
        "",
        "## Limitations",
        "",
        "- **World view of the period.** The training text reflects the views, "
        "biases and blind spots of its authors and editors: on class, gender, "
        "religion, nationality, race, colonialism and much else. The model "
        "reproduces them without comment, and it can write offensive text.",
        "- **Whose voice.** Printed sources favour educated, urban and official "
        "voices, Copenhagen above the provinces, and newspapers above everything "
        "else. Everyday speech, dialects and the lives of people who did not "
        "write for print are thin or missing.",
        "- **OCR noise.** Most text comes from optical character recognition of "
        "old print, much of it Fraktur. Misread letters, broken words, page "
        "headers and garbled passages are common, and the model has learned "
        "them too.",
        "- **No instruction tuning.** It continues text; it does not hold a "
        "conversation, answer questions or follow commands.",
        "- **Facts.** It invents names, dates, places and events with confidence. "
        "Check everything against the sources.",
        "- **Spelling.** It writes the orthography of its sources (aa, capitalised "
        "nouns), which varies over the period, and it handles modern Danish "
        "poorly.",
        "- **Small model.** At about 100 million parameters it loses the thread in "
        "long passages.",
        "",
        "## How to load it",
        "",
        "With Python and the `transformers` library (CPU is enough):",
        "",
        "```python",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        f'tokenizer = AutoTokenizer.from_pretrained("{repo_id}")',
        f'model = AutoModelForCausalLM.from_pretrained("{repo_id}")',
        "",
        'prompt = "Til Salg ved offentlig Auction"',
        'inputs = tokenizer(prompt, return_tensors="pt")',
        "output = model.generate(**inputs, max_new_tokens=60, do_sample=True,",
        "                        temperature=0.8, top_k=40)",
        "print(tokenizer.decode(output[0]))",
        "```",
        "",
        "Write prompts in the spelling of the period; modern spelling works less "
        "well. Use `do_sample=False` for the single most likely continuation.",
        "",
        "To score a passage, pass `labels=inputs.input_ids` to the model; the "
        "returned `loss` is the mean loss per token in nats.",
    ]
    if evaluation:
        v = evaluation["validation"]
        lines += ["", "## Evaluation", "",
                  f"On {v['rows']} held-out validation windows of {v['context']} "
                  f"tokens: loss {v['loss']:.3f} nats per token"
                  + (f", {v['bpb']:.3f} bits per byte" if "bpb" in v else "") + "."]
        if v.get("genres"):
            lines += ["", "| Genre | Loss |", "|---|---:|"]
            lines += [f"| {g} | {x:.3f} |" for g, x in v["genres"].items()]
    lines += [
        "",
        "## Provenance",
        "",
        f"- Run: `{c.name}`, step {step}, checkpoint SHA-256 "
        f"`{meta.get('weights_sha256', 'unknown')[:16]}`.",
        f"- Training code: commit `{str(meta.get('code', 'unknown'))[:12]}`.",
        f"- Tokenizer: `{c.data.tokenizer_repo}` at `{c.data.tokenizer_revision[:7]}`.",
        "- Weights only: the optimizer state of the training checkpoint is not "
        "included.",
        "",
    ]
    return "\n".join(lines)
