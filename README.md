# EGT309 Machine Maintenance Prediction (Team Caden)

**Group name:** Team Caden
**Group members:** `Lee Dong Geon`, `Han Jun Yi Joash`, `Yenuga Aryeesh`

Goal: predict `maintenance_required` (0 = no, 1 = yes) from sensor readings of 50 machines, so the maintenance team
can be alerted before a machine fails.

## 1. Who wrote which file

Each member wrote at least one `.py` file and can explain it in the code walkthrough.

| File | What it does | Written by |
| --- | --- | --- |
| `src/ingestion.py`  Loads the CSV into SQLite and reads it back with SQL 
| `src/preprocessing.py`  Time-based split, cleaning, feature engineering 
| `src/models.py` Builds the three models and their tuning grids from the config 
| `src/trainer.py`  Trains each model and tunes it with time-ordered cross-validation 
| `src/evaluator.py`  Metrics, confusion matrices, feature importance, result files 
| `src/pipeline.py`, `src/main.py`, `run.sh`  Runs all stages in order; command-line options 
| `src/config.yaml`  All settings (paths, features, models, tuning)  shared 
| `eda.ipynb`  Exploratory data analysis  

## 2. Project structure

```
data/proj_machine_readings.csv     raw data (a SQLite copy is built automatically)
src/                               pipeline code and config.yaml
eda.ipynb                          exploratory data analysis
saved_model/                       the best trained model for each feature set (.joblib)
outputs/                           results: comparison table, charts, tuned parameters
docker/                            Docker development environment
run.sh                             runs the whole pipeline
requirements.txt                   libraries and versions
```

## 3. How to run the pipeline

Needs Python 3.11 or newer. From the project folder:

```bash
pip install -r requirements.txt
bash run.sh                  # full run with tuning (about 2 minutes on 2 CPU cores)
bash run.sh --no-tuning      # quick run with fixed settings (about 30 seconds)
```

On Windows use Git Bash for `bash run.sh`, or run `python src/main.py` directly.

Useful options (all settings live in `src/config.yaml`, so no code edits are needed):

```bash
python src/main.py --models random_forest gradient_boosting
python src/main.py --feature-sets A_sensors_only
python src/main.py --config path/to/other_config.yaml
```

The run prints a comparison table and writes `outputs/model_comparison.csv`, `outputs/best_params.json`,
confusion-matrix and feature-importance charts, and the best models to `saved_model/`.
To use a saved model, add `src` to the Python path first, then
`joblib.load("saved_model/best_model_C_with_status_and_life.joblib")`. It contains the fitted preprocessor and model.

### Docker development environment

See `docker/DockerREADME.md`. In short: open a terminal in `docker/`, run `docker compose up --build`, then open
http://localhost:8888. The project is mounted at `/app`. Open a terminal in JupyterLab and run `bash run.sh` there to
run the pipeline inside the container. No Git is needed.

## 4. Key findings from the EDA (`eda.ipynb`)

- 100,000 readings from 50 machines. 19.7% need maintenance, so accuracy alone is misleading.
- `temperature` is missing in 14% of rows. The gaps look random (same rate in both classes).
- 6.7% of `vibration` values are negative, but their size and maintenance rate match the positive ones.
- Readings above 90 for temperature or beyond ±80 for vibration only occur in anomaly-flagged rows.
- `anomaly_flag`, `downtime_risk` and `failure_type` give away the answer (`downtime_risk` duplicates `anomaly_flag`).
  Every row with `machine_status = 2` (failure) needs maintenance. `predicted_remaining_life` of 24 hours or less
  means maintenance 88.5% of the time.
- Temperature and vibration differ between the classes. Humidity, pressure and energy consumption do not.
- Maintenance rates are similar across machines (about 17% to 21.5%), so `machine_id` is not useful.

## 5. Feature engineering and why

| Feature step | Reason |
| --- | --- |
| Fill missing `temperature` with the **training-set median** and add a `temperature_missing` flag | 14% is too many rows to drop. The median is robust to extremes. Fitting on training rows only avoids leaking test information. |
| Use `vibration_abs` (size of vibration) instead of `vibration` | The sign adds nothing: same average size and maintenance rate for negative and positive readings. |
| One-hot encode `machine_status` | The codes 0, 1, 2 are categories, not a scale. |
| Drop `anomaly_flag`, `downtime_risk`, `failure_type` | They determine the target on their own (leakage). |
| Drop `machine_id` | A label with no signal. |
| Keep humidity, pressure, energy consumption | They add almost nothing (importance near zero) but cost nothing, and correlation only rules out linear links. |

**Feature sets.** `machine_status` and `predicted_remaining_life` may not be known before a failure, so the pipeline
reports two honest versions of the problem:

- **A, sensors only:** the strict "predict from the readings" case.
- **C, sensors + `machine_status` + `predicted_remaining_life`:** if those columns are available at prediction time.

(`B_with_status` is also defined in `config.yaml` and can be switched on.)

**Split.** The last 20% of rows by time are the test set. Cross-validation inside the training data is also
time-ordered (`TimeSeriesSplit`), so a model is never validated on rows earlier than the ones it trained on.

## 6. Models, tuning and why

Three models of increasing flexibility:

1. **Logistic regression** (with feature scaling): a simple, interpretable baseline. It can only draw straight-line boundaries.
2. **Random forest:** many decision trees averaged together. It captures threshold rules (for example "temperature above 90") and is robust to outliers.
3. **Gradient boosting** (`HistGradientBoostingClassifier`): trees built one after another, each fixing the last one's mistakes. It is usually the strongest on tables of numbers and handles missing values natively.

All three use class weights to compensate for the 80/20 imbalance.

**Tuning:** `RandomizedSearchCV` with 3 time-ordered folds, scoring F1 on the maintenance class. Random search tries a
sample of the parameter grid instead of every combination, which keeps the run short. The best model per feature set is
chosen on the **cross-validation score**, never on the test set.

Tuning removed the random forest's overfitting: with default settings it scored F1 1.00 on the training data but 0.58 on
the test set (sensors only). After tuning, its training F1 is 0.58, matching the test F1.

## 7. Metrics

The cost of a miss (unplanned downtime) is higher than a false alarm, so **recall** on the maintenance class matters most,
but a model that alerts on everything is useless, so we report **F1** (the balance of precision and recall) as the main number.
We also report precision, ROC-AUC and PR-AUC. Accuracy is not used because always predicting "no maintenance" would score 80%.

## 8. Results (test set: last 20% of rows)

| Feature set | Model | Precision | Recall | F1 | ROC-AUC | Train F1 | CV F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: sensors only | Logistic regression | 0.298 | 0.620 | 0.402 | 0.688 | 0.388 | 0.387 |
| A: sensors only | Random forest | 0.999 | 0.405 | 0.577 | 0.723 | 0.578 | 0.577 |
| A: sensors only | Gradient boosting | 0.923 | 0.412 | 0.570 | 0.719 | 0.578 | 0.563 |
| C: + status + remaining life | Logistic regression | 0.871 | 0.986 | 0.925 | 0.997 | 0.921 | 0.919 |
| C: + status + remaining life | Random forest | 0.969 | 0.998 | 0.983 | 1.000 | 0.984 | 0.983 |
| C: + status + remaining life | **Gradient boosting (selected)** | 0.979 | 0.991 | 0.985 | 1.000 | 0.994 | 0.986 |

*Numbers can differ slightly on other machines or library versions.* Full table: `outputs/model_comparison.csv`;
tuned parameters: `outputs/best_params.json`.

**Reading the results**

- With **sensors only**, the best F1 is about 0.57. The models are very precise (they catch the extreme temperature and
  vibration cases) but recall is only about 40%: most maintenance readings are not visible in the sensors alone.
  Temperature and vibration are the only useful sensors (`outputs/feature_importance_A_sensors_only.png`).
- With **status and remaining life**, F1 reaches about 0.98. Those two columns carry most of the importance
  (`outputs/feature_importance_C_with_status_and_life.png`), so this score depends on them being known in advance.
- Gradient boosting and random forest are almost tied. Gradient boosting has the best cross-validation F1, so it is
  selected for set C. Logistic regression is clearly weaker because the rules are thresholds, not straight lines.
- Train, cross-validation and test F1 are close for the tuned models, so there is no sign of serious overfitting.
