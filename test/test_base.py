import pandas as pd
import pytest

from relbench.base import Table


def test_is_time_sorted():
    from relbench.base import is_time_sorted

    t = pd.to_datetime
    assert is_time_sorted(pd.Series(t(["2020-01-01", "2020-01-01", "2020-01-02"])))
    assert is_time_sorted(pd.Series(t(["2020-01-01", "2020-01-02", None])))
    assert not is_time_sorted(pd.Series(t(["2020-01-02", "2020-01-01"])))
    assert not is_time_sorted(pd.Series(t(["2020-01-01", None, "2020-01-02"])))


def test_table_upto_and_bounds():
    df = pd.DataFrame(
        {
            "t": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "x": [1, 2, 3],
        }
    )
    table = Table(df=df, fkey_col_to_pkey_table={}, time_col="t")
    assert len(table) == 3
    assert table.min_timestamp == pd.Timestamp("2020-01-01")
    assert table.max_timestamp == pd.Timestamp("2020-01-03")
    assert table.upto(pd.Timestamp("2020-01-02")).df["x"].tolist() == [1, 2]

    timeless = Table(df=df, fkey_col_to_pkey_table={})
    assert timeless.upto(pd.Timestamp("2020-01-01")) is timeless
    with pytest.raises(ValueError):
        timeless.min_timestamp


@pytest.mark.parametrize("time_col", ["timestamp", "event time", "event-time", "class"])
def test_table_upto_column_names(time_col):
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "parent_id": [0, 0, 1, 1],
            time_col: pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", None]),
        },
        index=[10, 20, 30, 40],
    )
    table = Table(
        df=df,
        fkey_col_to_pkey_table={"parent_id": "parent"},
        pkey_col="id",
        time_col=time_col,
    )

    result = table.upto(pd.Timestamp("2020-01-02"))

    pd.testing.assert_frame_equal(result.df, df.iloc[:2])
    assert result.pkey_col == table.pkey_col
    assert result.time_col == table.time_col
    assert result.fkey_col_to_pkey_table == table.fkey_col_to_pkey_table
    assert len(table) == 4


def test_get_db_is_pure_and_hides_rows_after_test_timestamp(dataset):
    db = dataset.get_db()
    full = dataset.get_db(upto_test_timestamp=False)
    assert db.max_timestamp <= dataset.test_timestamp < full.max_timestamp
    assert len(full.table_dict["review"]) == dataset.num_reviews
    assert len(db.table_dict["review"]) < dataset.num_reviews
    assert db.min_timestamp == full.min_timestamp
    again = dataset.get_db()
    for name, table in db.table_dict.items():
        pd.testing.assert_frame_equal(table.df, again.table_dict[name].df)
        if table.pkey_col is not None:
            assert table.df[table.pkey_col].tolist() == list(range(len(table)))
    review = db.table_dict["review"].df
    assert review["customer_id"].isna().any()
    assert review["customer_id"].dropna().lt(dataset.num_customers).all()
    assert dataset.make_db().table_dict["review"].df["customer_id"].notna().all()
