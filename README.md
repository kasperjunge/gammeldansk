<p align="center">
  <img src="docs/assets/bitters.png" width="144" alt="A pixel-art amber bitters bottle with a red cap and a curled moustache">
</p>

<h1 align="center">Gammeldansk</h1>
<p align="center">
  <strong>Distilled from two centuries of Danish.</strong><br>
  <sub>Small batch · 0% alcohol</sub>
</p>

Gammeldansk is a language model for historians. We're training it from
scratch on historical Danish, from roughly 1700 to 1920.

Can a model learn to spot an OCR error in an old newspaper while
leaving spellings like *Kjøbenhavn* alone?

## Tasting notes

An early model picked up the language of shipping reports. Geography
took a little longer.

> fra Rostock til Rostock

That's “from Rostock to Rostock”. At [step 900 of our first 100M run](docs/findings/main-100m-lessons.md),
the model could also turn a recipe into a parliamentary speech.

## Ingredients

Newspapers, books, letters, pamphlets and reference works. Here's what
a Copenhagen reader could pick up on 3 January 1749.

<p align="center">
  <a href="docs/assets/post-tidender-1749.jpg"><img src="docs/assets/post-tidender-1749.jpg" width="240" alt="Front page of the first issue of Kiøbenhavnske Danske Post-Tidender"></a><br>
  <sub>Kiøbenhavnske Danske Post-Tidender, No. I. Public domain, via
  <a href="https://commons.wikimedia.org/wiki/File:Berlingske-tidende-1749-side1.jpg">Wikimedia Commons</a>.</sub>
</p>

[Explore the sources](docs/corpus/sources.md) · [Read the corpus lessons](docs/corpus/lessons.md)

## Distillation

We train a small Transformer with a tokenizer built for historical Danish.
A run can start on a Mac mini and pick up where it left off on Kaggle
or Colab. Training currently requires access to the private dataset.

[Run locally](docs/runbooks/local-run.md) · [Build the corpus](docs/corpus/README.md) · [Read the docs](docs/README.md)
