import numpy as np
import polars as pl


def sorted_rows(seed: int, rows: int, *, keys: int = 7, span: int = 500) -> dict[str, np.ndarray]:
    """Integer rows sorted by ``(key, time)``, with repeated times and absent keys."""
    rng = np.random.default_rng(seed)
    key = rng.integers(0, keys, rows) * 3
    time = rng.integers(0, span, rows)
    order = np.lexsort((time, key))
    return {
        "key": key[order],
        "time": time[order],
        "price": rng.integers(990_000, 1_010_000, rows)[order],
        "size": rng.integers(1, 500, rows)[order],
        "value": rng.integers(-1_000_000, 1_000_000, rows)[order],
    }


def frame(columns: dict[str, np.ndarray]) -> pl.DataFrame:
    """A numpy result as a polars frame; a ``valid`` mask turns invalid rows into nulls."""
    columns = dict(columns)
    valid = columns.pop("valid", None)
    out = pl.DataFrame(columns)
    if valid is not None:
        out = out.with_columns(pl.when(pl.Series(valid)).then(pl.all()))
    return out
