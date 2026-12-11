# -*- coding: utf-8 -*-
"""NaN・numpy 型を含む結果を、ブラウザで読める JSON にして保存する"""
import json
import math
import numpy as np


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def dump(o, path, indent=None):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean(o), f, ensure_ascii=False, indent=indent, allow_nan=False, default=str)
