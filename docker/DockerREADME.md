# Docker environments

This folder has two Docker services. Neither needs Git: they use the project folder they sit in.
Install Docker Desktop and make sure it is running. Then open a terminal **in this `docker` folder**.

## 1. Development: view and run the code in JupyterLab

```bash
docker compose up --build
```

Open http://localhost:8888 in a browser. The project files are in the `/app` folder shown on the left.
Open `eda.ipynb` and choose Run > Run All Cells. Press Ctrl+C in the terminal to stop, then run
`docker compose down` to remove the container.

## 2. Pipeline: run the whole machine learning pipeline

```bash
docker compose run --rm --build pipeline
```

This builds a small image with the libraries from `requirements.txt` and runs `bash run.sh`: data ingestion
(SQLite), cleaning, training, tuning, evaluation and saving. It takes about 2 to 3 minutes, prints a comparison
table and exits. For a quick run (about 30 seconds) add the no-tuning option:

```bash
docker compose run --rm --build pipeline --no-tuning
```

Other options from `src/main.py` work the same way, for example
`docker compose run --rm pipeline --models random_forest --feature-sets A_sensors_only`.

The project folder is mounted into the container, so the results appear on your computer in `outputs/`
(comparison table, charts, tuned parameters) and `saved_model/` (the best model for each feature set).
All settings live in `src/config.yaml`.

## Viewing the results

The results are saved in the project folder, not inside the container, so they stay after the container stops:

- `outputs/model_comparison.csv`: precision, recall, F1 and AUC for every model and feature set
- `outputs/confusion_matrices_*.png` and `outputs/feature_importance_*.png`: charts
- `outputs/best_params.json`: the tuned settings
- `saved_model/`: the best trained model for each feature set

In JupyterLab (service 1), open the `outputs` folder in the file browser on the left and double-click a file to view it.
A finished run is already included in `outputs/`, so the results can be viewed without running anything.
