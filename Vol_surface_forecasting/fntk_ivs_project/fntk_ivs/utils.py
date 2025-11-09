import pandas as pd
from typing import List

def business_days(start: str, n: int) -> List[pd.Timestamp]:
    return list(pd.date_range(start, periods=n, freq="B"))
