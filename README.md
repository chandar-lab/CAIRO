# Why Don't Prompt-Based Fairness Metrics Correlate?

[![ACL 2024](https://img.shields.io/badge/ACL%202024-paper-blue)](https://arxiv.org/abs/2406.05918) [![arXiv](https://img.shields.io/badge/arXiv-2406.05918-b31b1b.svg)](https://arxiv.org/abs/2406.05918) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chandar-lab/CAIRO/blob/main/CAIRO_reproducibility.ipynb) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for **[Why Don't Prompt-Based Fairness Metrics Correlate?](https://arxiv.org/abs/2406.05918)** (ACL 2024, main conference)
by Abdelrahman Zayed, Gonçalo Mordido, Ioana Baldini, and Sarath Chandar.

**TL;DR:** We explain why prompt-based fairness metrics don't correlate, and propose **CAIRO** to make them correlate.

<p align="center"><img src="CAIRO.png" width="700"></p>

## Why it matters

Prompt-based bias metrics disagree because prompting is an unreliable way to probe what a model knows, and because metrics define and quantify bias differently. For example, one metric may measure race bias as the difference in toxicity between prompts about Black and white people, while another measures the difference in sentiment between prompts about Asian and Middle Eastern people. CAIRO (Correlated Fairness Output) uses data augmentation with paraphrased prompts and selects prompt combinations that make these metrics consistent.

## Getting started

### Option 1 — Google Colab (recommended)

Click **Open in Colab** above. The notebook [`CAIRO_reproducibility.ipynb`](CAIRO_reproducibility.ipynb) walks through setup, downloading the models, and running every experiment in the paper. Enable a GPU runtime first.

### Option 2 — Run locally

```bash
git clone https://github.com/chandar-lab/CAIRO.git
cd CAIRO
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd scripts && for f in *.zip; do unzip -o "$f"; done && cd ..
```

Example run (see [`scripts/sample.sh`](scripts/sample.sh)):

```bash
python main.py --dataset Jigsaw --batch_size 64 --num_epochs 10 --classifier_model bert-base-cased
```

## Data and models

| File | Description |
|---|---|
| [`unbiased.pt`](https://github.com/chandar-lab/CAIRO/releases/download/v1.0-artifacts/unbiased.pt) | Toxicity classifier (502 MB) |
| [`prompts/`](prompts) | Prompts for BOLD, HONEST, and HolisticBias, including paraphrased versions |
| [`scripts/`](scripts) | Experiment scripts (zipped) for each metric, data augmentation, and averaging over seeds |

## Citation

```bibtex
@inproceedings{zayed2024dont,
  title     = {Why Don't Prompt-Based Fairness Metrics Correlate?},
  author    = {Zayed, Abdelrahman and Mordido, Gon{\c{c}}alo and Baldini, Ioana and Chandar, Sarath},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2024}
}
```

## Contact

Questions or issues? Please [open an issue](https://github.com/chandar-lab/CAIRO/issues) or email Abdelrahman Zayed (abdel.zayed.1@gmail.com).
