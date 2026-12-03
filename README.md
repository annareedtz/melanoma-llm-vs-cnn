# General-purpose multimodal LLMs versus dedicated CNNs for melanoma detection

Code, frozen data splits and results for a group project in Health Informatics at UiT The Arctic University of Norway (2026).

**Authors:** Timothée Bruniaux, Karim Nasri, Anna Reedtz

We compare general-purpose multimodal large language models (GPT-4o and Claude, zero-shot and few-shot prompting) with two fine-tuned convolutional neural networks (ResNet50 and EfficientNet-B0) for classifying dermoscopic images as melanoma or benign nevus. All arms classify the same 200 histopathology-confirmed test images from HAM10000.

## Repository structure

```
src/train_cnn_local.py            Data split (Increment 0) and CNN training (Increment 1)
src/predict_cnn_test.py           CNN predictions on the frozen test set (Increment 3, run once)
notebooks/ham10000_llm_arms.ipynb LLM pilot (Increment 2) and test run (Increment 3)
analysis/analyze.py               Statistical analysis, tables and figures (Increment 5)
results/cnn/                      Frozen splits, training logs, thresholds, software versions
results/llm/                      Prompts, raw LLM outputs, tidy predictions
results/analysis/                 Tables (CSV + LaTeX), figures (PNG + PDF), summary
requirements.txt                  Python packages
```

The images themselves are **not** included. Only image IDs are shared, as required by the dataset licence and our ethics plan.

## 1. Get the data

Download HAM10000 from Harvard Dataverse, doi:[10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), after accepting the CC BY-NC 4.0 licence. You need:

- `HAM10000_images_part_1.zip`
- `HAM10000_images_part_2.zip`
- `HAM10000_metadata`

Put them in a folder called `ham10000` **next to** this repository folder (not inside it):

```
Assignment_3/
├── ham10000/               the three downloaded files (never committed)
└── melanoma-llm-vs-cnn/    this repository
```

All commands below are run from inside `melanoma-llm-vs-cnn`.

## 2. Set up Python

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Data split and CNN training

Run from the repository folder:

```
python3 src/train_cnn_local.py --data-dir ../ham10000 --out-dir results/cnn --split-only
python3 src/train_cnn_local.py --data-dir ../ham10000 --out-dir results/cnn --workers 6
```

- The split is by lesion with a fixed seed (42), so the same split is produced every time. The script refuses to overwrite an existing `test_ids.csv` with a different split.
- Test and validation sets contain only histopathology-confirmed lesions, one image per lesion (test: 100 melanoma + 100 nevi; validation: 20 + 20). All other melanoma and nevus images form the training pool.
- Models start from ImageNet weights (timm), are trained with class-weighted cross-entropy, AdamW and early stopping on AUC (15 % of training lesions held out). The decision threshold is chosen on the validation set with Youden's index.
- Outputs in `results/cnn/`: `train_ids.csv`, `val_ids.csv`, `test_ids.csv`, `*_trainlog.csv`, `*_threshold.json`, `cnn_validation_results.csv`, `versions.json`. Model weights (`*.pt`) are not committed because of their size.

Hardware used: Apple M4 Pro (PyTorch MPS backend). Exact software versions are in `results/cnn/versions.json`.

## 4. LLM arms

Run `notebooks/ham10000_llm_arms.ipynb` in Jupyter on your own computer (or in Google Colab). Locally, set the API keys in Terminal and start Jupyter from the repository folder:

```
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
jupyter notebook
```

The notebook reads the split files from `results/cnn/` and writes everything to `results/llm/`. Data sharing for model training must be turned off in both API accounts (condition from UiT's data protection officer, Sikt).

- One request per image, no conversation history, random order, temperature 0, original image resolution.
- Few-shot: 4 fixed, histopathology-confirmed examples from the training pool (2 melanoma, 2 nevi).
- Network errors are retried up to 3 times; refusals and answers that are not valid JSON are recorded as invalid, not retried.
- 50 test images are queried 3 times per arm to measure test–retest agreement.
- Every request is logged with model version, time (UTC), tokens and raw answer.

Outputs in `results/llm/`: `prompts_*.json`, `val_*.jsonl`, `test_*.jsonl`, `retest_ids.json`, `llm_test_predictions.csv`.

Model identifiers and run dates: see `results/llm/llm_test_predictions.csv` (columns `model_version`, `time_utc`).

## 5. CNN test predictions (once)

When the test set and thresholds are frozen:

```
python3 src/predict_cnn_test.py --data-dir ../ham10000 --out-dir results/cnn --confirm-frozen
```

This writes `results/cnn/cnn_test_predictions.csv`. The script refuses to overwrite an existing file.

## 6. Analysis

```
python3 analysis/analyze.py
```

- Main analysis: repeat 1 of every LLM arm; invalid answers count as wrong and get the worst-case probability for AUC (0 for a melanoma, 1 for a nevus).
- Sensitivity, specificity, accuracy, F1 and AUC with 95 % stratified, paired bootstrap CIs (2 000 resamples, seed 42).
- Paired comparisons of each LLM arm with the best CNN (chosen on validation AUC) and of few-shot with zero-shot (SQ1): McNemar's exact test for sensitivity (melanomas) and specificity (nevi), DeLong's test for AUC, Bonferroni correction across all comparisons.
- Comparability with the CNN is reported against the prespecified margin of 0.05 AUC, both as planned (|ΔAUC| < 0.05 and CI including 0) and as non-inferiority (lower CI bound > −0.05).
- Test–retest agreement (SQ2): share of images with identical answers, Fleiss' κ and mean pairwise Cohen's κ over 3 repeats, with invalid answers as a separate category.
- Sensitivity analysis with invalid answers excluded.

Outputs are written to `results/analysis/`.

## Ethics and data

HAM10000 is a public, de-identified dataset (Tschandl et al., *Sci Data* 2018;5:180161). No patients or participants were recruited. UiT's data protection officer (Sikt) was contacted before images were sent to commercial APIs; see the report for details.

## Licence

Code: MIT licence (see `LICENSE`). The HAM10000 data are licensed CC BY-NC 4.0 by their authors and are not redistributed here.

## Citation

Bruniaux T, Nasri K, Reedtz A. General-purpose multimodal large language models versus dedicated convolutional neural networks for melanoma detection in dermoscopic images. Group report, Health Informatics, UiT The Arctic University of Norway, 2026.
