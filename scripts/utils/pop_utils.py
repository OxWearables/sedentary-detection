import pandas as pd
import json
from pathlib import Path
from collections import Counter


def read_json(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)


def drop_non_unique(obj):
    if isinstance(obj, list):
        counts = Counter(obj)
        return [x for x in obj if counts[x] == 1]

    elif isinstance(obj, pd.DataFrame):
        return obj[~obj.index.duplicated(keep=False)]

    else:
        raise TypeError("Unsupported type: must be list or pandas DataFrame")


def extract_id(file, sep="_"):
    return Path(file).stem.split(sep)[0]
