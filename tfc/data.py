"""Load the TFC III Hong Kong daily visitor-arrival data."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "pre-training_data.xlsx"


def load_wide(path=DATA_PATH) -> pd.DataFrame:
    """Return a date-indexed frame with one column per series, named '<control point> | <origin>'."""
    raw = pd.read_excel(path, header=[0, 1])
    names, control_point = [], None
    for top, origin in raw.columns[1:]:
        if not str(top).startswith("Unnamed"):
            control_point = top
        names.append(f"{control_point} | {origin}")
    wide = raw.iloc[:, 1:].astype(float)
    wide.columns = names
    wide.index = pd.DatetimeIndex(pd.to_datetime(raw.iloc[:, 0]), name="date")
    return wide.asfreq("D")
