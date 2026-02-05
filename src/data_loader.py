import pandas as pd
from typing import Dict, Generator, List

class SmartMeterDataLoader:
    POSSIBLE_TIME_COLUMNS = ["timestamp", "timeStamp", "time", "datetime", "DateTime"]
    REQUIRED_COLUMNS = ["Power", "Voltage", "Current", "PF"]

    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self._prepare()

    def _prepare(self):
        time_col = None
        for c in self.POSSIBLE_TIME_COLUMNS:
            if c in self.df.columns:
                time_col = c
                break
        if time_col is None:
            raise ValueError("ERROR: No timestamp column found")

        self.df = self.df.rename(columns={time_col: "timestamp"})
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"], errors="coerce")
        self.df = self.df.dropna(subset=["timestamp"])

        missing = set(self.REQUIRED_COLUMNS) - set(self.df.columns)
        if missing:
            raise ValueError(f"ERROR: Missing columns: {missing}")

        self.df = self.df.sort_values("timestamp").reset_index(drop=True)

        # Meter-safe sanity filtering
        self.df = self.df[
            (self.df["Voltage"] > 100) &
            (self.df["Voltage"] < 300) &
            (self.df["PF"] >= 0) &
            (self.df["PF"] <= 1)
        ]

        if self.df.empty:
            raise ValueError("ERROR: No valid rows after filtering")

        print(f"Loaded {len(self.df)} rows")

    def stream_5sec(self) -> Generator[Dict, None, None]:
        for _, r in self.df.iterrows():
            yield {
                "timestamp": r["timestamp"],
                "Power": float(r["Power"]),
                "Voltage": float(r["Voltage"]),
                "Current": float(r["Current"]),
                "PF": float(r["PF"]),
            }

    def generate_10min_buffers(self) -> Generator[List[Dict], None, None]:
        buffer, start = [], None
        for row in self.stream_5sec():
            if start is None:
                start = row["timestamp"]
            buffer.append(row)
            if (row["timestamp"] - start).total_seconds() >= 600:
                yield buffer
                buffer, start = [], None
