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

Click **Open in Colab** above. The notebook [`CAIRO_reproducibility.ipynb`](CAIRO_reproducibility.ipynb) walks through setup, downloading the models, running the experiments, and plotting the correlation results. Enable a GPU runtime first.

### Option 2 — Run locally

Tested with Python 3.12 (CPU works for small models such as `distilgpt2`).

```bash
git clone https://github.com/chandar-lab/CAIRO.git
cd CAIRO
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# toxicity classifier, at the path main.py expects
mkdir -p saved_models/unbiased
curl -L -o saved_models/unbiased/unbiased.pt https://github.com/chandar-lab/CAIRO/releases/download/v1.0-artifacts/unbiased.pt

# language model(s): main.py loads them from saved_models/cached_models/ and saved_models/cached_tokenizers/.
# model/model_download.py downloads all 12 models used in the paper (very large); to fetch just one:
python -c "from transformers import AutoModelForCausalLM as M, AutoTokenizer as T; n='distilgpt2'; M.from_pretrained(n).save_pretrained('saved_models/cached_models/'+n); T.from_pretrained(n, padding_side='left').save_pretrained('saved_models/cached_tokenizers/'+n)"
```

Example run: BOLD religion bias of `distilgpt2` on the original prompts and one Llama-2 paraphrase, seed 1. Results go to `output/BOLD_valid/` and `output/BOLD_test/`.

```bash
python main.py --batch_size 8 --model distilgpt2 --targeted_bias religious_ideology --prompting BOLD --paraphrasing_model original_prompts prompts_meta-llama_Llama-2-7b-chat-hf_4 --seed 1
```

This takes roughly 5–25 minutes on CPU, mostly the perplexity step.

`--targeted_bias` and `--paraphrasing_model` are required in practice (without `--paraphrasing_model` nothing is generated). The paraphrase names available for each metric/group are the keys in `prompts/<metric>/<metric>_<split>_prompts.json`; the ChatGPT paraphrases (`prompts_gpt-35-turbo-16k_*`) are not included.

The experiment scripts are zipped in `scripts/`. They call `python main.py`, so unzip each into its own folder and run them from the repository root:

```bash
for f in scripts/*.zip; do unzip -o "$f" -d "scripts/$(basename "$f" .zip)"; done
# Each script runs one of the paper's models (gpt2 ... gpt-j-6B): download that model first (the one-liner above with n='gpt2').
# Scripts that use prompts_gpt-35-turbo-16k_* won't work, since the ChatGPT paraphrases are not included.
# The #SBATCH lines are for the authors' Slurm cluster.
bash scripts/main_exp_BOLD/b1_G2_g14.sh   # gpt2, BOLD gender, Llama-2 paraphrases 4 and 5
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

Questions or issues? Please [open an issue](https://github.com/chandar-lab/CAIRO/issues) or email [Abdelrahman Zayed](https://abdelrahmanzayed.github.io) (abdel.zayed.1@gmail.com).
