import pytest

from ds_agent.sandbox import UnsafeCodeError, run_pandas_code


def test_last_expression_is_returned(small_df):
    out = run_pandas_code("df.groupby('ville')['ventes'].sum()", small_df)
    assert "Nantes" in out and "310" in out


def test_print_output_is_captured(small_df):
    assert run_pandas_code("print(len(df))", small_df) == "6"


def test_original_dataframe_is_not_modified(small_df):
    run_pandas_code("df['ventes'] = 0", small_df)
    assert small_df["ventes"].sum() == 655


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "from os import system",
        "__import__('os')",
        "open('/etc/passwd').read()",
        "df.__class__",
        "eval('1+1')",
        "getattr(df, 'values')",
        "while True: pass",
    ],
)
def test_forbidden_code_is_rejected(small_df, code):
    with pytest.raises(UnsafeCodeError):
        run_pandas_code(code, small_df)


def test_syntax_error_is_reported(small_df):
    with pytest.raises(ValueError, match="syntaxe"):
        run_pandas_code("df.groupby(", small_df)


def test_runtime_error_propagates(small_df):
    with pytest.raises(KeyError):
        run_pandas_code("df['inexistante']", small_df)


def test_long_output_is_truncated(small_df):
    out = run_pandas_code("'x' * 10000", small_df)
    assert "tronquée" in out and len(out) < 4200
