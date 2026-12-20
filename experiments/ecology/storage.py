"""Write small summaries without overwriting an archived run."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported result field {type(value).__name__}")


def save_json(path, value):
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, default=as_json,
                      allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.link(temporary, path)
        finally:
            temporary.unlink()
