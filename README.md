# Breast Cancer Classification — Leakage-Safe Machine Learning Pipeline

## Project overview

This repository is a reproducible educational machine-learning project for the Equilym Technologies AI/ML Engineer technical assessment, Set A. It classifies samples in scikit-learn's public Breast Cancer Wisconsin Diagnostic dataset as **malignant (0)** or **benign (1)**. It is not a clinical diagnostic system.

## Key results

| Result | Value |
|---|---:|
| Selected model | Logistic Regression |
| Held-out accuracy | 98.25% |
| Malignant precision | 97.62% |
| Malignant recall | 97.62% |
| Malignant F1 score | 97.62% |
| Correct held-out predictions | 112 / 114 |
| Automated tests | 17 / 17 passed |

## Problem, dataset, and architecture

The dataset is loaded directly with `sklearn.datasets.load_breast_cancer()`; it contains 569 samples, 30 numerical features, 212 malignant samples (37.26%), and 357 benign samples (62.74%). The label mapping is `0 = Malignant`, `1 = Benign`. Dataset documentation: [scikit-learn Breast Cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).

```mermaid
flowchart LR
  D[load_breast_cancer] --> E[EDA and duplicate checks]
  E --> S[Stratified 80/20 split]
  S --> C[5-fold CV on training set only]
  C --> M[Select final pipeline]
  M --> T[One held-out test evaluation]
  M --> J[model.joblib]
  J --> P[predict.py / FastAPI]
```

## Repository structure

```text
train.py                  # EDA, split, cross-validation, test evaluation, artifact generation
predict.py                # validated standalone and reusable inference
app.py                    # optional FastAPI endpoint
tests/test_prediction.py  # inference validation tests
tests/test_api.py         # API endpoint tests
results/                  # generated tables, reports, JSON, error analysis
figures/                  # generated PNG visualizations
model.joblib              # selected fitted preprocessing + model pipeline
feature_names.json        # exact ordered 30-feature schema
example_input.json        # valid public-dataset example
```

## Exploratory data analysis

The generated [EDA summary](results/eda_summary.txt) includes the first ten rows, dimensions, feature names, labels, data types, missing-value report, duplicate policy, class counts, and observations. The full descriptive statistics are in [summary_statistics.csv](results/summary_statistics.csv).

- Missing values: **0** in every column (0 total).
- Exact duplicate rows: **0**; identical feature rows: **0**. The documented policy is to remove repeated feature vectors before splitting if found, preventing an identical vector from appearing in both partitions. No rows were removed in this run.
- Class distribution:

  ![Class distribution](figures/class_distribution.png)

- Thirty-feature correlations:

  ![Correlation heatmap](figures/correlation_heatmap.png)

The five strongest absolute Pearson correlations with the target were calculated **only on the training partition**: `worst concave points` (-0.7982), `worst perimeter` (-0.7834), `mean concave points` (-0.7799), `worst radius` (-0.7764), and `mean perimeter` (-0.7451). These are exploratory associations; they do not establish causation or clinical importance.

![Five informative features](figures/informative_features.png)

Two data-supported observations are: the dataset has more benign than malignant samples (62.74% vs. 37.26%), and `worst concave points` has the strongest absolute training-only target correlation (0.7982).

## Preprocessing, splitting, and leakage prevention

The code uses `train_test_split(..., test_size=0.20, random_state=42, stratify=y)`, producing 455 training samples (170 malignant, 285 benign) and 114 held-out test samples (42 malignant, 72 benign). All models are scikit-learn `Pipeline` objects. No missing values were found, so imputation is not needed; Logistic Regression uses `StandardScaler` inside its pipeline. Therefore each CV fold learns preprocessing solely from its own fold-training partition. Random Forest does not need feature scaling because tree splits are based on threshold order rather than feature magnitude.

The held-out test partition was not used for feature correlation, CV, model selection, or tuning. All 30 original features are retained.

## Five-fold stratified cross-validation and model selection

The only CV data is the training partition, using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The DummyClassifier is a baseline. Logistic Regression and Random Forest were chosen as practical implementation choices because the supplied Set A text did not name the two classifiers.

Selection was specified before the test evaluation: among non-baseline models, select the greatest mean malignant recall; break ties using malignant F1, malignant precision, then accuracy. Malignant uses `pos_label=0` throughout.

| Model | Accuracy (mean ± SD) | Malignant precision | Malignant recall | Malignant F1 |
|---|---:|---:|---:|---:|
| Dummy (most frequent) | 0.6264 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Logistic Regression | 0.9780 ± 0.0110 | 0.9770 ± 0.0240 | **0.9647 ± 0.0322** | **0.9703 ± 0.0151** |
| Random Forest | 0.9648 ± 0.0197 | 0.9498 ± 0.0449 | 0.9588 ± 0.0395 | 0.9533 ± 0.0254 |

The selected model is **Logistic Regression** because it has the highest training-CV malignant recall and also the strongest malignant F1 and accuracy in this comparison. Logistic Regression benefits from scaling and is interpretable as a linear baseline; Random Forest models nonlinear interactions without scaling but is less directly interpretable. The dummy baseline confirms that simply predicting the majority class is unacceptable for the malignant class. The source CSV is [model_comparison.csv](results/model_comparison.csv).

![Cross-validation model comparison](figures/model_comparison.png)

## Final held-out evaluation and error analysis

The selected pipeline was fitted once on all 455 training samples and evaluated once on the untouched 114-sample test partition.

| Metric | Result |
|---|---:|
| Accuracy | 0.9825 |
| Malignant precision | 0.9762 |
| Malignant recall | 0.9762 |
| Malignant F1 | 0.9762 |
| Benign recall / specificity | 0.9861 |
| False-positive rate | 0.0139 |
| False-negative rate | 0.0238 |

The confusion matrix uses label order `[0, 1]`: `[[41, 1], [1, 71]]`. Thus 42 actual malignant cases contained 41 correctly identified malignant samples and **1 missed malignant case**; there was **1 benign false alarm**. Manual malignant recall is `41 / (41 + 1) = 0.9762`, agreeing with the reported metric. Per-class, macro, and weighted metrics are in [classification_report.txt](results/classification_report.txt). [error_analysis.csv](results/error_analysis.csv) contains only public dataset indices, labels, probabilities, and feature values for the two errors.

![Held-out confusion matrix](figures/confusion_matrix.png)

High accuracy alone can hide clinically concerning misses, particularly when classes are imbalanced. A false negative is a malignant sample predicted as benign, while a false positive is a benign sample predicted as malignant. Both matter: missed malignant cases may delay follow-up, while false alarms create unnecessary anxiety and downstream work. This selected model is a reasonable educational trade-off under the pre-defined CV rule, not evidence of clinical validity.

## Special reasoning question: recall versus benign false alarms

Malignant recall is the fraction of actual malignant samples detected: `TP / (TP + FN)`. A false negative is an actual malignant sample predicted benign; a benign false alarm is an actual benign sample predicted malignant. If a system lowers the probability threshold required to call a case malignant, it generally predicts malignant more often. That can increase malignant recall but can also raise the benign false-positive rate. It does **not** guarantee a strict increase at every threshold: if no samples fall between two thresholds, predictions—and therefore false alarms—do not change.

Monitor malignant recall, malignant precision, specificity (benign recall), false-positive rate, and false-negative rate together. Precision-recall and ROC curves, derived using training-validation or out-of-fold training predictions, show the threshold trade-off. Threshold selection must not be tuned against the held-out test set. Any real deployment additionally requires independent external validation, clinical workflow assessment, calibrated risk communication, regulatory review, and medical expertise.

## Serialization and prediction

`model.joblib` serializes the complete fitted pipeline, including preprocessing. `feature_names.json` stores the exact ordered schema. `example_input.json` is a 30-value example drawn from the public educational dataset.

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe predict.py --input example_input.json
```

The prediction script validates that input is a one-dimensional JSON array of exactly 30 finite numerical, non-boolean values. It returns class ID, class name, and class-mapped malignant/benign probabilities. It maps probability columns from the fitted pipeline's `classes_` attribute rather than assuming an order. Inputs must use this exact sequence:

`mean radius`, `mean texture`, `mean perimeter`, `mean area`, `mean smoothness`, `mean compactness`, `mean concavity`, `mean concave points`, `mean symmetry`, `mean fractal dimension`, `radius error`, `texture error`, `perimeter error`, `area error`, `smoothness error`, `compactness error`, `concavity error`, `concave points error`, `symmetry error`, `fractal dimension error`, `worst radius`, `worst texture`, `worst perimeter`, `worst area`, `worst smoothness`, `worst compactness`, `worst concavity`, `worst concave points`, `worst symmetry`, `worst fractal dimension`.

Actual executed output for the committed example:

```json
{
  "class_id": 1,
  "prediction": "Benign",
  "probabilities": {
    "malignant": 0.00004921112352285206,
    "benign": 0.9999507888764771
  },
  "disclaimer": "Educational use only; this is not a clinically validated diagnostic system."
}
```

## FastAPI bonus

The optional API is implemented and reuses `predict.py` validation and inference logic. The model is cached after its first load and is never retrained by the service.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Endpoints: `GET /` (project and disclaimer), `GET /health` (artifact availability), and `POST /predict` with `{"features": [30 ordered numeric values]}`. Swagger is available at `http://127.0.0.1:8000/docs`.

## Setup and testing

Verified runtime: **Python 3.11.9**, which satisfies the assessment requirement of Python 3.10 or later. The pinned dependency set was verified only on Python 3.11.9; other Python versions have not been tested. Create an environment and install exactly the tested direct dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m pytest -q
```

### Windows application-control note

In the assessment workstation, the newest available pandas and scikit-learn wheels were blocked by Windows application-control policy at import time. The pinned `pandas==2.3.3` and `scikit-learn==1.7.2` versions in `requirements.txt` were then installed, trained, and tested successfully with Python 3.11.9. This is an environment-compatibility adjustment only; it does not change the dataset, split, pipelines, cross-validation, model-selection rule, or held-out evaluation.

Tests cover valid inference, model loading, probability mapping, count/dimension validation, non-numeric values, null values, booleans, NaN, and infinities; FastAPI tests cover health, valid and invalid predictions, and malformed request bodies.

## Manual verification

The submitter personally performed the following checks:

- Verified Python 3.11.9 and confirmed `pip check` returned no broken requirements.
- Ran training successfully and reproduced the existing cross-validation and held-out test metrics.
- Ran the CLI prediction example; it returned **Benign** with probabilities matching the stored example.
- Ran the automated suite: **17 / 17 tests passed in 1.82 seconds**, with one non-blocking third-party deprecation warning.
- Started the FastAPI server and loaded the Swagger UI successfully.
- Confirmed `GET /` returned HTTP 200.
- Confirmed valid `POST /predict` returned HTTP 200 and matched CLI inference.
- Confirmed `POST /predict` with three features returned HTTP 422 with: `Exactly 30 feature values are required; received 3.`

## Limitations and educational disclaimer

This small public dataset and a single held-out split have uncertainty. Results may not generalize to a new population. The model has not been externally validated, prospectively evaluated, calibrated for clinical use, or clinically validated. It must not be used to diagnose, treat, or make decisions about any person.

## References

1. [scikit-learn Breast Cancer dataset API](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
2. [scikit-learn Pipeline documentation](https://scikit-learn.org/stable/modules/compose.html#pipeline)
3. [scikit-learn model evaluation documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)

## Transparent AI assistance disclosure

OpenAI Codex and ChatGPT were used substantively for project planning, code generation, implementation guidance, debugging, documentation, and automated test assistance. The submitter personally performed the manual verification documented above. This disclosure does not claim that the submitter independently wrote all project code.
