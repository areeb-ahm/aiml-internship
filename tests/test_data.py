import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.data import clean_data

def test_clean_data():
    fake_data = pd.DataFrame({
        "TotalCharges": ["100.5", " ", "50.0"],
        "tenure": [2, 0, 1]
    })

    cleaned = clean_data(fake_data)

    assert cleaned["TotalCharges"].isna().sum() == 0
    assert cleaned["TotalCharges"].iloc[1] == 0
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
