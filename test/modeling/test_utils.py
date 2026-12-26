import numpy as np
import pandas as pd
import pytest

import relbench.modeling.utils as modeling_utils
from relbench.base import Database, Table
from relbench.modeling.utils import get_stype_proposal, to_unix_time


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_to_unix_time_resolution(unit):
    times = pd.Series(
        ["1969-12-31 23:59:59", "2024-01-02", pd.NaT], dtype=f"datetime64[{unit}]"
    )
    seconds = to_unix_time(times)
    assert seconds.dtype == np.int64
    assert seconds.tolist() == [-1, 1704153600, pd.NaT.value // 1_000_000_000]


def test_to_unix_time_offset_and_fraction():
    times = pd.Series(
        ["1970-01-01T00:59:59.750+01:00", "1970-01-01T01:00:01.125+01:00"]
    )
    assert to_unix_time(times).tolist() == [-1, 1]


def _large_db(num_rows=5_000):
    # More rows than the 1,000 that get_stype_proposal samples, so the sample matters.
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "id": np.arange(num_rows),
            "code": rng.integers(0, 50, num_rows),
            "amount": rng.normal(size=num_rows),
        }
    )
    return Database({"t": Table(df=df, fkey_col_to_pkey_table={}, pkey_col="id")})


def test_get_stype_proposal_samples_the_same_rows(monkeypatch):
    sampled = []
    infer = modeling_utils.infer_df_stype

    def recording_infer(df):
        sampled.append(tuple(df.index))
        return infer(df)

    monkeypatch.setattr(modeling_utils, "infer_df_stype", recording_infer)
    db = _large_db()

    first = get_stype_proposal(db)
    second = get_stype_proposal(db)

    assert len(sampled[0]) == 1_000
    assert sampled[0] == sampled[1]
    assert first == second
