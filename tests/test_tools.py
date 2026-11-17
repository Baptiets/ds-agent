import pytest

from ds_agent.tools import build_tools


@pytest.fixture
def tools(session):
    return {tool.name: tool for tool in build_tools(session)}


def test_expected_tools_are_exposed(tools):
    assert set(tools) == {
        "dataset_overview",
        "describe_column",
        "run_pandas",
        "make_chart",
        "search_data_dictionary",
    }


def test_dataset_overview(tools):
    out = tools["dataset_overview"].invoke({})
    assert "6 lignes × 3 colonnes" in out
    assert "temperature" in out and "1 manquantes" in out


def test_describe_numeric_and_categorical(tools):
    assert "mean" in tools["describe_column"].invoke({"column": "ventes"})
    assert "Rennes" in tools["describe_column"].invoke({"column": "ville"})


def test_unknown_column_raises_clear_error(tools):
    with pytest.raises(ValueError, match="Colonne inconnue"):
        tools["describe_column"].invoke({"column": "prix"})


def test_run_pandas(tools):
    assert "655" in tools["run_pandas"].invoke({"code": "df['ventes'].sum()"})


@pytest.mark.parametrize(
    "args",
    [
        {"kind": "histogram", "x": "ventes"},
        {"kind": "bar", "x": "ville"},
        {"kind": "bar", "x": "ville", "y": "ventes"},
        {"kind": "scatter", "x": "temperature", "y": "ventes"},
        {"kind": "line", "x": "temperature", "y": "ventes"},
        {"kind": "box", "x": "ventes"},
        {"kind": "box", "x": "ville", "y": "ventes"},
    ],
)
def test_make_chart_writes_png(tools, session, args):
    out = tools["make_chart"].invoke(args)
    assert "chart_1.png" in out
    assert session.chart_paths[0].exists()


def test_scatter_requires_y(tools):
    with pytest.raises(ValueError, match="nécessite une colonne y"):
        tools["make_chart"].invoke({"kind": "scatter", "x": "ventes"})


def test_search_without_dictionary(tools):
    assert "Aucun dictionnaire" in tools["search_data_dictionary"].invoke({"query": "ventes"})


def test_search_with_dictionary(example_session):
    tools = {tool.name: tool for tool in build_tools(example_session)}
    out = tools["search_data_dictionary"].invoke({"query": "code erreur capteur -40"})
    assert "temperature_c" in out
