<p align="center">
  <img src="docs/assets/bitters.png" width="144" alt="A pixel-art amber bitters bottle with a red cap and a curled moustache">
</p>

<h1 align="center">Gammeldansk</h1>
<p align="center">
  <strong>Distilled from two centuries of Danish.</strong><br>
  <sub>Small batch · 0% alcohol</sub>
</p>

Can a language model spot an OCR error in an old Danish newspaper
while leaving spellings like *Kjøbenhavn* alone?

We're preparing to train Gammeldansk from scratch on Danish texts
from the 1700s and 1800s. Training hasn't started yet.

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

We'll train both the tokenizer and the model on the 1700–1899 training split.
The training software can start a run on a Mac mini and resume it
on Kaggle or Colab. Training currently requires access to the private dataset.

[Run a smoke test](docs/README.md#local-smoke-test) · [Build the corpus](docs/corpus/README.md) · [Read the docs](docs/README.md)
