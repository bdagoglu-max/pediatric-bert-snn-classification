# Pediatric Clinical Text Classification with Dense BERT and Hybrid BERT-SNN Models

This repository provides code and reproducibility materials for the **neural-model component** of the study *Classification of Pediatric Anamnesis Texts Using Dense BERT and Hybrid BERT-SNN Models: Performance, Latency, and Spike-Activity Analysis*.

## Repository scope

The repository documents the dense BERT and hybrid BERT-SNN workflow used in the study, including:

- text preprocessing and negation handling,
- study-specific ICD-10-based diagnostic grouping,
- BERT [CLS] and BERT mean-pooling baselines,
- repeat-coded LIF and LIF-NR heads,
- individual-coded PSN and BPSN heads,
- BPSN with class-weighted focal loss,
- overall and class-wise classification metrics,
- raw and row-normalized confusion matrices,
- inference-latency measurement,
- spike-rate calculation, and
- the spike-activity-derived analytical proxy for the spiking classification component.

This repository is **not presented as a complete reproduction package for every analysis in the manuscript**. In particular, the clinical dataset, the repeated traditional-machine-learning baseline, and manuscript-level inferential statistical tests are outside the scope of this public package.

## Data availability

The clinical-text dataset is not included because it originates from pediatric electronic health records and is subject to institutional and data-privacy restrictions. No real patient text or patient-level identifiers are included in this repository.

## Files

- `bert_snn_pipeline.py` — neural training and evaluation pipeline
- `icd10_mapping.csv` — study-specific ICD-10 grouping definitions
- `stopwords.txt` — study-specific stop-word list
- `negation_terms.txt` — negation terms used by the preprocessing function
- `lexical_replacements.csv` — lexical normalization rules
- `neural_run_seeds.txt` — neural-model run seeds
- `model_configuration.json` — main experimental settings
- `preprocessing_rules.md` — reproducible preprocessing description
- `data_and_privacy.md` — data-sharing and privacy notes

## Main experimental settings

- Encoder: `dbmdz/bert-base-turkish-cased`
- Maximum sequence length: 128
- Batch size: 16
- Epochs: 2
- Learning rate: 2e-5
- Dropout: 0.10
- Gradient clipping: 1.0
- Fixed split seed: 42
- Validation/test proportions: 0.15 / 0.15
- Neural run seeds: 11, 22, 33, 44, 55, 66, 77, 88, 99, 110
- Repeat-coded SNN time steps: T=4
- Spike penalty coefficient: 0.10
- Focal-loss gamma: 1.0

### Run seeds in the manuscript

The default neural-only configuration above includes seed 110 and omits seed 42 as a model run. The manuscript's cross-model comparisons use the ten run seeds shared by all eight models: 11, 22, 33, 42, 44, 55, 66, 77, 88, and 99. To run the neural models with that list, set `CFG.RUN_SEEDS` in `bert_snn_pipeline.py` accordingly. The fixed data split uses `SPLIT_SEED = 42`; this is separate from the model run seeds. The JSON and text files document settings; the pipeline reads its settings from `CFG`.

## Running the pipeline

1. Create a Python environment and install the dependencies:

```bash
pip install -r requirements.txt
```

2. Place an authorized local input file outside version control and update the data path/column names in `CFG` inside `bert_snn_pipeline.py`.

3. Run:

```bash
python bert_snn_pipeline.py
```

The code writes per-run metrics, class-wise metrics, prediction bundles, and raw/normalized confusion matrices, followed by mean ± standard-deviation summaries across neural-model runs.

## Energy-proxy interpretation

The spike-activity-derived analytical proxy applies only to the spike-based classification component after the dense BERT encoder. It is not a measurement of whole-model energy use and should not be interpreted as end-to-end energy savings.

## Software environment

The study was run in a Kaggle environment using Python 3.12.13, PyTorch 2.10.0, CUDA 12.8, Transformers 5.0.0, scikit-learn 1.6.1, NumPy 2.0.2, and pandas 2.3.3. GPU-specific PyTorch/CUDA installation may require an environment-specific wheel.

## Citation

Please cite the associated manuscript when using this code. A persistent Zenodo DOI can be added after the GitHub release is archived.
