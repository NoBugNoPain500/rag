# Vietnamese Bi-Encoder RAG Router

Vietnamese RAG router trained from a flat labeled-text dataset. Raw CSVs in `data/raw/` remain unchanged. The active training input is `data/processed/labeled_texts.csv` with exactly `sample_id,label,text`; triplet metadata is not used.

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

## Prepare the merged dataset

Create the flat, 1,800-row training CSV from the source data:

```bash
python -m src.flatten_triplets
```

Anchor and positive labels come from the source. The v1 hard-negative labels were inferred by intent rules and confirmed by the project owner. The export contains no triplet links or roles.

## Train

```bash
python run_pipeline.py
```

Or execute each stage in order:

```bash
python -m src.make_labeled_split
python -m src.train_labeled
```

The split is stratified by label (80/20, seed 42). Texts pass through the existing VnCoreNLP segmenter and cache. The encoder remains frozen; Logistic Regression `C` is selected by 5-fold CV on train, then metrics are reported on valid. TripletLoss is no longer used because the flat dataset intentionally discards triplet relationships.

## Notebook

Open `notebooks/vietnamese_bi_encoder_router.ipynb` and run cells from top to bottom. It mirrors the flat-data training stages.

## Important evaluation caveat

The configured mapping `procedural_howto → single_hop` is an assumption because training has no dedicated procedure label. It affects 20 of 100 test examples. The test set has no `structured_agg` examples. See the Markdown guide and `reports/test_metrics.json` for these notes.
