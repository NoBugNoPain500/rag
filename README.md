# Vietnamese Bi-Encoder RAG Router

Reproduction of the pipeline described in `HUONG_DAN_AGENT_vietnamese_bi_encoder_router.md`. The raw CSVs in `data/raw/` are source copies; do not edit them. The project trains a PhoBERT bi-encoder with triplet loss and then a logistic regression head. Test data is evaluated only at the final pipeline step.

## Setup

Requires Python 3.10+ and Java 8+ for VnCoreNLP. In a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
java -version
```

Model and VnCoreNLP artifacts are downloaded when first used, so the machine needs network access for setup/model loading. To use this project from GitHub, push this directory to your repository and run:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>
```

The notebook bootstraps `https://github.com/NoBugNoPain500/rag.git` if it is not already running in a checkout. That repository must contain this pipeline (`config.yaml`, `src/`) and the expected CSVs under `data/raw/`. The Hugging Face model remains `bkai-foundation-models/vietnamese-bi-encoder` as specified.

## Run from the beginning

```bash
python run_pipeline.py
```

Or execute each stage in order:

```bash
python -m src.make_split
python -m src.baseline
python -m src.train_encoder
python -m src.train_head
python -m src.evaluate_test
```

The first run starts VnCoreNLP, creates a persistent segmentation cache, creates grouped train/valid splits and downloads the encoder. Later runs reuse the saved split and segmentation cache; avoid rerunning `src.make_split` after committing the split. The runner preserves an existing split and creates it only when either split file is missing.

## Notebook

Open `notebooks/vietnamese_bi_encoder_router.ipynb` and run cells from top to bottom. It mirrors the scripts and displays intermediate checks/results.

## Important evaluation caveat

The configured mapping `procedural_howto → single_hop` is an assumption because training has no dedicated procedure label. It affects 20 of 100 test examples. The test set has no `structured_agg` examples. See the Markdown guide and `reports/test_metrics.json` for these notes.
