"""Data ingestion: load the raw CSV into a SQLite database, then read it back with SQL."""
import logging
from contextlib import closing
import sqlite3
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class DataIngestion:
    """Builds a SQLite database from the CSV (once) and reads the readings from it."""

    def __init__(self, config: dict, project_root: Path):
        self.csv_path = project_root / config["paths"]["csv"]
        self.db_path = project_root / config["paths"]["database"]
        self.table = config["data"]["table"]
        self.time_column = config["data"]["time_column"]
        self.rebuild = config["data"]["rebuild_database"]

    def build_database(self) -> None:
        """Write the CSV into a SQLite table, replacing the table if it already exists."""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")
        logger.info("Building SQLite database %s from %s", self.db_path.name, self.csv_path.name)
        raw = pd.read_csv(self.csv_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn:
            raw.to_sql(self.table, conn, if_exists="replace", index=False)
            conn.commit()

    def _database_ready(self) -> bool: 
        """True when the database file exists and already contains the table."""
        if not self.db_path.exists():
            return False
        with closing(sqlite3.connect(self.db_path)) as conn:
            found = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (self.table,)
            ).fetchone()
        return found is not None

    def load(self) -> pd.DataFrame:
        """Return all readings from the database, ordered by time."""
        if self.rebuild or not self._database_ready():
            self.build_database()
        query = f"SELECT * FROM {self.table} ORDER BY {self.time_column}"
        with closing(sqlite3.connect(self.db_path)) as conn:
            df = pd.read_sql_query(query, conn)
        df[self.time_column] = pd.to_datetime(df[self.time_column])
        logger.info("Loaded %d rows and %d columns from SQLite", *df.shape)
        return df
