# CSC311 Machine Learning Challenge

A random forest classifier that predicts which of three paintings a student is describing, based on their answers to a survey:

- *The Persistence of Memory* (Dalí)
- *The Starry Night* (Van Gogh)
- *The Water Lily Pond* (Monet)

The random forest is implemented from scratch. The submitted `pred.py` runs inference using only `numpy`, `pandas` and the Python standard library, as the course requires (no sklearn or other ML libraries).

## Repository layout

```
pred.py                                  inference script: predict_all(csv_path) -> list of painting names
rf_model.json                            trained forest (150 trees) + TF-IDF vocab, cleaning caps, label map
notebooks/random_forests_experiment.ipynb  cleaning, exploration, RF implementation, tuning, baselines, export
```

`pred.py` and `rf_model.json` must sit in the same folder.

## Usage

```python
from pred import predict_all
predictions = predict_all("test_set.csv")
```

The CSV must have the same columns as the original survey export.

## Pipeline

**Cleaning**
- Drop rows with 9 or more missing answers.
- Parse Likert answers ("4 - Agree" → 4), clip to 1–5.
- Clip emotion intensity to 1–10; cap colour and object counts at the 99th percentile.
- Parse the willingness-to-pay answer as a number, clip to [0, 99th percentile], then apply `log1p`.
- One-hot encode the multi-select room, companion and season questions.
- Impute missing values with the per-painting median (numeric) or mode (binary flags).

**Features (172 total)**
- 22 structured features from the cleaning above.
- 150 TF-IDF features: the 50 most class-skewed terms from each free-text question (how it makes you feel, food, soundtrack), with simple stemming and a custom stopword list. The vocabulary is fit on the training split only.

**Split:** stratified 70 / 15 / 15 train / validation / test, `random_state=42`.

## Results

Hyperparameters were tuned one at a time on the validation set:

| Hyperparameter | Value |
|---|---|
| TF-IDF terms per text column | 50 |
| `n_estimators` | 150 |
| `max_depth` | 20 |
| `min_samples_split` | 5 |
| `max_features` | sqrt |

Validation accuracy compared with baseline models on the same features:

| Model | Train | Validation |
|---|---|---|
| **Random forest (ours)** | 0.992 | **0.959** |
| Logistic regression | 0.973 | 0.913 |
| MLP neural network | 0.950 | 0.900 |
| Gaussian Naive Bayes | 0.858 | 0.797 |
| Majority class | | 0.336 |

On the held-out test split (models retrained on train + validation), the random forest scored **0.930**, compared with 0.892 for the best MLP configuration.

## Running the notebook

The notebook expects the course dataset as `ml_challenge_dataset.csv` in the working directory. The dataset is not included in this repository.
