# General-purpose multimodal LLMs versus dedicated CNNs for melanoma detection

Code, frozen data splits and results for a group project in Health Informatics at UiT The Arctic University of Norway (2026).

**Authors:** Timothée Bruniaux, Karim Nasri, Anna Reedtz

We compare general-purpose multimodal large language models (GPT-4o and Claude, zero-shot and few-shot prompting) with two fine-tuned convolutional neural networks (ResNet50 and EfficientNet-B0) for classifying dermoscopic images as melanoma or benign nevus. All arms classify the same 200 histopathology-confirmed test images from HAM10000.

## Repository structure

```
src/train_cnn_local.py            Data split (Increment 0) and CNN training (Increment 1)
notebooks/ham10000_llm_arms.ipynb LLM pilot (Increment 2) and test run (Increment 3), Google Colab
analysis/                         Statistical analysis, tables and figures (Increment 5)
results/cnn/                      Frozen splits, training logs, thresholds, software versions
results/llm/                      Prompts, raw LLM outputs, tidy predictions
requirements.txt                  Python packages
```

The images themselves are **not** included. Only image IDs are shared, as required by the dataset licence and our ethics plan.

## 1. Get the data

Download HAM10000 from Harvard Dataverse, doi:[10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), after accepting the CC BY-NC 4.0 licence. You need:

- `HAM10000_images_part_1.zip`
- `HAM10000_images_part_2.zip`
- `HAM10000_metadata`

Put them in a folder **outside** this repository, e.g. `~/ham10000`.

## 2. Set up Python

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Data split and CNN training

Run from the repository folder:

```
python3 src/train_cnn_local.py --data-dir ~/ham10000 --out-dir results/cnn --split-only
python3 src/train_cnn_local.py --data-dir ~/ham10000 --out-dir results/cnn --workers 6
```

- The split is by lesion with a fixed seed (42), so the same split is produced every time. The script refuses to overwrite an existing `test_ids.csv` with a different split.
- Test and validation sets contain only histopathology-confirmed lesions, one image per lesion (test: 100 melanoma + 100 nevi; validation: 20 + 20). All other melanoma and nevus images form the training pool.
- Models start from ImageNet weights (timm), are trained with class-weighted cross-entropy, AdamW and early stopping on AUC (15 % of training lesions held out). The decision threshold is chosen on the validation set with Youden's index.
- Outputs in `results/cnn/`: `train_ids.csv`, `val_ids.csv`, `test_ids.csv`, `*_trainlog.csv`, `*_threshold.json`, `cnn_validation_results.csv`, `versions.json`. Model weights (`*.pt`) are not committed because of their size.

Hardware used: Apple M4 Pro (PyTorch MPS backend). Exact software versions are in `results/cnn/versions.json`.

## 4. LLM arms

Open `notebooks/ham10000_llm_arms.ipynb` in Google Colab. It reads the split files from `results/cnn/` (copy them to the Drive folder set in the notebook) and needs API keys stored as Colab secrets (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).

- One request per image, no conversation history, random order, temperature 0, original image resolution.
- Few-shot: 4 fixed, histopathology-confirmed examples from the training pool (2 melanoma, 2 nevi).
- Network errors are retried up to 3 times; refusals and answers that are not valid JSON are recorded as invalid, not retried.
- 50 test images are queried 3 times per arm to measure test–retest agreement.
- Every request is logged with model version, time (UTC), tokens and raw answer.

Copy the outputs (`prompts_*.json`, `val_*.jsonl`, `test_*.jsonl`, `llm_test_predictions.csv`, `retest_ids.json`) to `results/llm/`.

Model identifiers and run dates: see `results/llm/llm_test_predictions.csv` (columns `model_version`, `time_utc`).

## 5. Analysis

See `analysis/`. Primary outcomes: sensitivity, specificity and AUC with 95 % bootstrap confidence intervals (2 000 resamples). Paired comparisons: McNemar's test (sensitivity, specificity) and DeLong's test (AUC), Bonferroni-corrected.

## Ethics and data

HAM10000 is a public, de-identified dataset (Tschandl et al., *Sci Data* 2018;5:180161). No patients or participants were recruited. UiT's data protection officer (Sikt) was contacted before images were sent to commercial APIs; see the report for details.

## Licence

Code: MIT licence (see `LICENSE`). The HAM10000 data are licensed CC BY-NC 4.0 by their authors and are not redistributed here.

## Citation

Bruniaux T, Nasri K, Reedtz A. General-purpose multimodal large language models versus dedicated convolutional neural networks for melanoma detection in dermoscopic images. Group report, Health Informatics, UiT The Arctic University of Norway, 2026.
