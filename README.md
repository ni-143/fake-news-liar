# Fake News Veracity Prediction on LIAR

Six-class truthfulness prediction (pants-fire to true) on the LIAR dataset,
comparing TF-IDF baselines, fine-tuned RoBERTa, and a RoBERTa + metadata fusion model.

## Key finding: label leakage
LIAR's speaker credit-history counts already include the current statement,
which inflates scores. Subtracting the statement's own label from the counts
cut TF-IDF + metadata validation accuracy from 35.1% to 26.9%. All models
here use the corrected counts.

## Results (test set, mean ± std over 3 seeds)
| Model | Accuracy | Macro F1 |
|---|---|---|
| RoBERTa, text only | 28.3% ± 0.5 | 27.9% ± 0.3 |
| RoBERTa + metadata (fusion) | 30.5% ± 1.2 | 30.6% ± 1.4 |

Validation baselines: TF-IDF + LR 23.8% acc / 22.3% macro F1; TF-IDF + corrected
metadata 26.9% / 27.3%. The fusion gain is small and close to seed noise;
it is clearest on the rare `pants-fire` class.

![validation](results/validation_macro_f1.png)
![test](results/test_results.png)

## Repository
- `notebooks/01_eda_and_baselines.ipynb` – EDA, TF-IDF baselines, leakage fix (CPU)
- `notebooks/02_roberta_text_only_colab.ipynb` – text-only RoBERTa (Colab T4)
- `notebooks/03_roberta_fusion_colab.ipynb` – fusion model, 3-seed ablation, test run (Colab T4)
- `notebooks/04_results_visualization.ipynb` – result charts

## Reproduce
1. Download LIAR from https://www.cs.ucsb.edu/~william/data/liar_dataset.zip and place `train.tsv`, `valid.tsv`, `test.tsv` in `data/`.
2. Run notebook 01 to create the corrected CSVs in `processed/`.
3. Upload `processed/` to Google Drive and run notebooks 02 and 03 on a Colab GPU.

Data and model weights are not included in this repository.

## Limitations
Single dataset, short political statements, small fusion gain, and the test set
was used once for the final numbers.
