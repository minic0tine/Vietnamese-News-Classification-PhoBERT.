# Vietnamese News Classification with PhoBERT

Compares a fine-tuned [PhoBERT](https://huggingface.co/vinai/phobert-base) with four neural networks trained from scratch on Vietnamese news topic classification: KimCNN, BiLSTM with attention, RCNN and a Transformer encoder.

On a 10-topic public benchmark, PhoBERT reaches **82.7% accuracy**, against 67.5% for the best of the other models.

## Experiments

| Notebook | Training data | Test data | Topics |
| :--- | :--- | :--- | :---: |
| [S1: in-domain](notebooks/S1_vnexpress_in_domain.ipynb) | VnExpress, 1,860 articles | VnExpress, 233 articles | 4 |
| [S2: public benchmark](notebooks/S2_public_benchmark.ipynb) | NamSyntax, 3,600 samples | NamSyntax, 1,000 samples | 10 |
| [S3: cross-domain](notebooks/S3_cross_domain.ipynb) | VnExpress, 921 articles | NamSyntax, 200 samples | 2 |

NamSyntax is the public dataset [`NamSyntax/vietnamese-news-classification`](https://huggingface.co/datasets/NamSyntax/vietnamese-news-classification). S2 and S3 use a balanced subsample of its titles and descriptions.

## Results

Test accuracy, from the outputs saved in the notebooks:

| Model | S1 | S2 | S3 |
| :--- | :---: | :---: | :---: |
| KimCNN | **97.0%** | 66.7% | **56.0%** |
| BiLSTM + Attention | 24.9% ¹ | 45.4% | 53.5% |
| RCNN | 96.6% | 67.5% | 53.5% |
| Transformer encoder | 93.1% | 45.8% | ² |
| PhoBERT | 93% ¹ | **82.7%** | ² |

¹ No completed training run is saved. The BiLSTM output predicts a single class for every article, and PhoBERT training was interrupted before evaluation.<br>
² Training was not completed in the saved notebook.

- With only four topics and full articles, simple models already do very well (S1).
- With ten topics and short texts, pre-training makes a clear difference (S2).
- Models trained on VnExpress transfer poorly to another source: the three completed runs score close to the 50% expected by chance (S3).

## Data

The files in `data/` contain VnExpress articles.

| File | Rows | Contents |
| :--- | :---: | :--- |
| `vnexpress_3000.csv` | 2,370 | Raw text and label, 5 topics |
| `train.csv`, `val.csv`, `test.csv` | 1,860 / 232 / 233 | Stratified 80/10/10 split, 4 topics |

The split covers Business (Kinh doanh), Real estate (Bất động sản), Cars (Xe) and Science (Khoa học). Entertainment (Giải trí) is left out because it has only 45 articles. Text is lowercased, stripped of punctuation and word-segmented with `pyvi`.

## Method

PhoBERT is fine-tuned end to end with AdamW at a learning rate of 2e-5. The classifier is a dropout layer (0.1) and a linear layer on the first token's output, with inputs truncated to 128 tokens. The other models learn 128-dimensional embeddings from scratch on inputs of up to 300 tokens.

## Running the notebooks

The notebooks were written for Google Colab, and a GPU is recommended. To run them locally:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

S1 and S3 read their data from a Google Drive folder. Change those paths to the files in `data/`. S1 starts from `vnexpress_filtered.csv`, which is `vnexpress_3000.csv` without the Entertainment rows. S2 and S3 download the NamSyntax dataset automatically.

## Project structure

```text
├── data/               # VnExpress articles and splits
├── notebooks/          # One notebook per experiment
└── requirements.txt
```
