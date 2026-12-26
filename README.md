# Data Analysis with scikit-learn

Preprocessing, representation, modelling and evaluation on two public datasets: Titanic (tabular data) and 20 Newsgroups (text). The notebook is written in French.

## Results

**Titanic**: survival prediction, 712 training and 179 test passengers.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression (tuned) | 0.799 | 0.790 | 0.652 | 0.714 |
| Random forest (tuned) | 0.805 | 0.827 | 0.623 | 0.711 |
| Random forest, age not binned | **0.810** | 0.797 | **0.681** | **0.734** |

**20 Newsgroups**: 6 categories, 3,403 training and 2,265 test documents.

| Pipeline | Accuracy | Macro F1 |
|---|---|---|
| Word counts + Naive Bayes | **0.821** | **0.815** |
| TF-IDF + logistic regression | 0.819 | 0.809 |
| TF-IDF with bigrams + logistic regression | 0.819 | 0.808 |

The three text pipelines are within one point of each other, so the simplest one is a reasonable choice.

## What is inside

- Missing values, outliers and class balance
- `Pipeline` and `ColumnTransformer`, so that preprocessing is fitted on training data only
- 5-fold cross-validation and grid search
- Confusion matrices, ROC curves, feature importance and error analysis

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook titanic_and_20newsgroups.ipynb
```

Both datasets are downloaded automatically on the first run.

## Author

Nour Charif Rafaki, individual project at EMSI Casablanca, 2025-2026.
