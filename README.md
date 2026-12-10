# EGT309 Machine Maintenance Prediction (Team Caden)

**Group name:** Team Caden

**Group members:** Lee Dong Geon, Han Jun Yi Joash, Yenuga Aryeesh

## 1. Project Overview

The aim of our project is to predict whether a machine requires maintenance based on its readings. This can help the maintenance team identify potential problems and reduce unexpected machine downtime.

Our dataset contains 100,000 readings from 50 machines. The target column is `maintenance_required`, where 0 means maintenance is not required and 1 means maintenance is required.


## 2. Project Structure

| File or folder | Description |
| --- | --- |
| `data/` | Contains the original CSV dataset |
| `src/` | Python scripts and configuration file |
| `eda.ipynb` | EDA and findings |
| `saved_model/` | Best trained models |
| `outputs/` | Model results, graphs and tuning parameters |
| `docker/` | Docker environments: JupyterLab for development and a container that runs the pipeline |
| `run.sh` | Script to run the pipeline |
| `requirements.txt` | Required Python libraries |

### Who Wrote Which File

| File or folder | What it does | Written by |
| --- | --- | --- |
| `src/ingestion.py` | Loads the CSV into SQLite and reads it back with SQL | Ian (Lee Dong Geon) |
| `src/preprocessing.py` | Time-based split, cleaning and feature engineering | Ian (Lee Dong Geon) |
| `src/models.py` | Builds the three models and their tuning settings | Ian (Lee Dong Geon) |
| `src/trainer.py` | Trains and tunes each model | Ian (Lee Dong Geon) |
| `src/evaluator.py` | Calculates metrics, draws charts and saves the results | Ian (Lee Dong Geon) |
| `src/pipeline.py`, `src/main.py`, `run.sh` | Runs all the stages in order and handles command-line options | Ian (Lee Dong Geon) |
| `src/config.yaml` | All pipeline settings | Ian (Lee Dong Geon) |
| `eda.ipynb` | Exploratory data analysis | Ian (Lee Dong Geon) and Han Jun Yi Joash |
| `docker/Dockerfile`, `docker/docker-compose.yml` (development environment) | JupyterLab container for viewing and running the code | Han Jun Yi Joash |
| `docker/Dockerfile.pipeline`, pipeline service in `docker/docker-compose.yml` | Container that runs the pipeline | Ian (Lee Dong Geon), with Yenuga Aryeesh helping on the Week 8 Docker work |
| Repository setup, `requirements.txt` | Creating the repository, folder structure and package list | Han Jun Yi Joash |
| `README.md`, `docker/DockerREADME.md` | Project and Docker documentation | Ian (Lee Dong Geon), reviewed by Han Jun Yi Joash |

Han Jun Yi Joash also reviewed and merged the pull requests for the pipeline, and Yenuga Aryeesh reviewed and helped with the Week 8 Docker containerization.

## 3. How to Run the Project

The pipeline was tested using Python 3.13.

Open the project folder in VS Code and enter the following commands in the terminal:

```bash
python -m pip install -r requirements.txt
python src/main.py
```

The first command installs the required libraries. The second command runs the full machine learning pipeline, including data preprocessing, training, tuning and evaluation.

To run the pipeline without hyperparameter tuning:

```bash
python src/main.py --no-tuning
```

To train specific models:

```bash
python src/main.py --models random_forest gradient_boosting
```

To use only sensor readings:

```bash
python src/main.py --feature-sets A_sensors_only
```

To use a different configuration file:

```bash
python src/main.py --config path/to/other_config.yaml
```

The pipeline settings can also be changed in `src/config.yaml` without editing the Python scripts.

After the pipeline finishes, the evaluation results will be stored in `outputs/` and the best trained models will be stored in `saved_model/`.

The saved `.joblib` files contain the fitted preprocessor and model, allowing them to be reused without retraining. The `src` directory must be added to the Python path before loading them with `joblib.load()`.

### Running with Docker

Make sure Docker Desktop is running before entering the commands below.

#### Development environment

From the main project folder, run:

```bash
cd docker
docker compose up -d --build jupyter
```

Open http://localhost:8888 to access JupyterLab. The project folder is mounted at `/app`, allowing us to access and edit the project files inside the container.

#### Machine learning pipeline

From the docker folder, run:

```bash
docker compose build pipeline
docker compose run --rm pipeline
```

The first build takes a few minutes. The full pipeline run takes about 2 to 3 minutes. For a quick run of about 30 seconds, add the no-tuning option:

```bash
docker compose run --rm pipeline --no-tuning
```

The pipeline automatically imports the data, performs preprocessing, trains and tunes the models, and generates the evaluation results.

The results are saved in the `outputs/` folder and the selected models are saved in `saved_model/`.

We tested the pipeline both locally using Python and inside Docker. Both environments produced the same model evaluation scores.

#### Viewing the results

The project folder is mounted into the containers, so the results appear on your own computer in the `outputs/` folder (comparison table, confusion matrices, feature importance charts and tuned parameters) and in `saved_model/`. In the JupyterLab development environment, open the `outputs` folder in the file browser on the left and double-click a `.png` or `.csv` file to view it. A finished run is already included in `outputs/`, so the results can be viewed without running anything. Running the pipeline again overwrites these files with the new run.

#### Stopping Docker

To stop the development container, run:

```bash
docker compose down
```

For more information, refer to `docker/DockerREADME.md`.

## 4. EDA Findings

During our exploratory data analysis, we found the following:

- The dataset contains 100,000 readings from 50 machines.
- Around 19.7% of the readings require maintenance. This shows that the dataset is imbalanced.
- Around 14% of temperature readings are missing.
- Around 6.7% of vibration readings are negative. The negative and positive readings have similar magnitudes and maintenance rates.
- Extreme temperature and vibration readings are associated with anomaly-flagged rows.
- `anomaly_flag`, `downtime_risk` and `failure_type` are closely related to the target and may cause data leakage.
- All readings with a machine status of 2 (failure) require maintenance.
- Around 88.5% of readings with a predicted remaining life of 24 hours or less require maintenance.
- Temperature and vibration show clearer differences between the maintenance and non-maintenance classes.
- Humidity, pressure and energy consumption show less obvious relationships with the target.
- Maintenance rates are similar across the 50 machines, ranging from around 17% to 21.5%.

These findings helped us decide how to clean the data and which features to use for model training.

## 5. Data Preprocessing and Feature Engineering

| Method | Reason |
| --- | --- |
| Median imputation for temperature | Around 14% of the temperature values are missing. Removing these rows would result in unnecessary data loss. The median is also less affected by extreme values. |
| Add a temperature missing flag | Allows the model to check whether missing temperature values are useful for prediction. |
| Convert vibration to absolute values | Negative and positive vibration readings have similar patterns, so we focus on the magnitude. |
| One-hot encode machine status | Machine status contains categories rather than continuous numerical values. |
| Remove anomaly flag, downtime risk and failure type | These columns are closely related to the target and could lead to data leakage. |
| Remove machine ID | Maintenance rates are similar across machines, suggesting that machine ID may have limited usefulness. |
| Keep humidity, pressure and energy consumption | Although their relationships with maintenance are weaker, we kept them to allow the models to explore possible patterns. |

The median is calculated using the training data instead of the test data.

### Feature Sets

We used two feature sets to compare how different inputs affect the models.

**Feature Set A: Sensors only**

Uses the sensor readings without machine status and predicted remaining life. This allows us to evaluate how well maintenance can be predicted using sensor data alone.

**Feature Set C: Sensors, machine status and predicted remaining life**

Includes machine status and predicted remaining life in addition to sensor readings.

We wanted to see how much these additional features improve the results. However, they may not always be available before a machine fails, so we need to be careful when interpreting the results.

Feature Set B, which includes sensors and machine status, is also available in the configuration file.

### Training and Testing Split

We used an 80:20 chronological split.

The earlier 80% of the readings are used for training, while the later 20% are used for testing.

We chose this method because the data contains timestamps. Training on earlier readings and testing on later readings is closer to how the model would be used in a real situation.

## 6. Model Selection and Justification

We selected three machine learning models for this project.

### Logistic Regression

We chose Logistic Regression as our baseline model because it is simple and easy to interpret.

It allows us to compare the performance of a basic classification model against more complex models. However, it may struggle to capture non-linear relationships between sensor readings and maintenance requirements.

### Random Forest

We chose Random Forest because it can identify complex patterns and threshold-based relationships in the data.

For example, a machine may require maintenance when its temperature or vibration exceeds a certain level.

Random Forest combines multiple decision trees, which helps reduce overfitting compared to using a single decision tree.

### Gradient Boosting

We used HistGradientBoostingClassifier as our Gradient Boosting model.

It builds trees sequentially, with each new tree learning from the errors of the previous trees. We chose this model because it can capture complex relationships in numerical and tabular data.

All three models use class weights to account for the imbalance between maintenance and non-maintenance readings.

### Hyperparameter Tuning

We used RandomizedSearchCV to find suitable hyperparameters for each model.

Instead of testing every possible combination, random search tests selected combinations. This reduces the time needed for tuning.

We also used TimeSeriesSplit with three folds to maintain the chronological order of the data during cross-validation.

F1-score is used to compare the different hyperparameter combinations. During the tuned run, the best model for each feature set is selected based on its cross-validation F1-score.

Before tuning, Random Forest achieved a training F1-score of approximately 1.00 but a test F1-score of approximately 0.58 for Feature Set A. After tuning, the training and testing scores became much closer, suggesting that overfitting was reduced.

## 7. Evaluation Metrics

We used the following metrics to evaluate our models:

| Metric | Reason |
| --- | --- |
| Precision | Measures how often a maintenance prediction is correct. |
| Recall | Measures how many actual maintenance cases are detected. |
| F1-score | Provides a balance between precision and recall. |
| ROC-AUC | Measures how well the model distinguishes between the two classes. |
| PR-AUC | Helps evaluate model performance when the dataset is imbalanced. |

We chose F1-score as our main comparison metric because around 80% of the readings do not require maintenance.

If a model always predicts that maintenance is not required, it could achieve around 80% accuracy without correctly detecting any maintenance cases.

Recall is also important because missing a maintenance case could lead to machine failure and downtime.

However, too many incorrect maintenance alerts could waste time and resources. Therefore, we also consider precision when comparing the models.

## 8. Model Results

The following results were obtained using the last 20% of the dataset as the test set.

| Feature Set | Model | Precision | Recall | F1 | ROC-AUC | Train F1 | CV F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | Logistic Regression | 0.298 | 0.620 | 0.402 | 0.688 | 0.388 | 0.387 |
| A | Random Forest | 0.999 | 0.405 | 0.577 | 0.723 | 0.578 | 0.577 |
| A | Gradient Boosting | 0.923 | 0.412 | 0.570 | 0.719 | 0.578 | 0.563 |
| C | Logistic Regression | 0.871 | 0.986 | 0.925 | 0.997 | 0.921 | 0.919 |
| C | Random Forest | 0.969 | 0.998 | 0.983 | 1.000 | 0.984 | 0.983 |
| C | Gradient Boosting | 0.979 | 0.991 | 0.985 | 1.000 | 0.994 | 0.986 |

Results may differ slightly depending on the environment and library versions.

### Feature Set A Results

Random Forest was selected for Feature Set A because it achieved the highest cross-validation F1-score.

It achieved a test F1-score of approximately 0.577. Although its precision was high, its recall was only around 40.5%.

This means that most of its maintenance predictions were correct, but it missed many actual maintenance cases.

### Feature Set C Results

Gradient Boosting was selected for Feature Set C because it achieved the highest cross-validation F1-score.

It achieved a test F1-score of approximately 0.985, which was slightly higher than Random Forest.

The results show that adding machine status and predicted remaining life significantly improved model performance.

However, this also means that the model depends heavily on these two features. They must be available before maintenance is required for the model to be useful for early prediction.

## 9. Feature Importance

We used permutation importance to identify which features contributed most to the selected models.

For Feature Set A, temperature and vibration were the most important features.

For Feature Set C, machine failure status and predicted remaining life were the most important features, followed by temperature and vibration.

These results are consistent with our EDA findings.

## 10. Pipeline Outputs

The following files are generated after running the pipeline:

| Output | Description |
| --- | --- |
| `outputs/model_comparison.csv` | Evaluation results for all model configurations |
| `outputs/best_params.json` | Best hyperparameters found during tuning |
| `outputs/confusion_matrices_A_sensors_only.png` | Confusion matrices for Feature Set A |
| `outputs/confusion_matrices_C_with_status_and_life.png` | Confusion matrices for Feature Set C |
| `outputs/feature_importance_A_sensors_only.png` | Feature importance for Feature Set A |
| `outputs/feature_importance_C_with_status_and_life.png` | Feature importance for Feature Set C |
| `saved_model/best_model_A_sensors_only.joblib` | Trained Random Forest model and preprocessor |
| `saved_model/best_model_C_with_status_and_life.joblib` | Trained Gradient Boosting model and preprocessor |

## 11. Conclusion and Limitations

We successfully developed a machine learning pipeline that imports, processes, trains, tunes and evaluates the models.

Random Forest performed best when using sensor readings alone, while Gradient Boosting performed best when machine status and predicted remaining life were included.

Although Feature Set C achieved much better results, we cannot assume that these results represent early maintenance prediction unless the additional features are available before failure.

Feature Set A provides a sensor-only alternative, but its recall needs improvement.

The training, cross-validation and testing results are relatively close after tuning. However, this does not rule out data leakage or overfitting.

Future improvements include fitting preprocessing separately within each cross-validation fold and improving recall without generating too many false alarms.