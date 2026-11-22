
import pytest
from fastapi.testclient import TestClient

from ds_agent import api
from ds_agent.agent import AgentResult, AgentStep
from ds_agent.config import Settings, get_settings

CSV = b"ville;ventes\nRennes;100\nNantes;150\n"


@pytest.fixture
def client(tmp_path):
    settings = Settings(openai_api_key="test", ds_agent_output_dir=tmp_path / "outputs")
    api.app.dependency_overrides[get_settings] = lambda: settings
    api.app.dependency_overrides[api.llm_dependency] = lambda: object()
    api.app.dependency_overrides[api.embeddings_dependency] = lambda: None
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_analyze_returns_report_and_serves_charts(client, monkeypatch):
    def fake_run_agent(question, session, llm, max_steps):
        assert list(session.df.columns) == ["ville", "ventes"]  # séparateur ; détecté
        path = session.next_chart_path()
        path.write_bytes(b"\x89PNG fake")
        session.chart_paths.append(path)
        step = AgentStep(tool_name="dataset_overview", tool_args={}, output="ok")
        return AgentResult(report="## Synthèse", steps=[step], charts=list(session.chart_paths))

    monkeypatch.setattr(api, "run_agent", fake_run_agent)
    response = client.post("/analyze", files={"file": ("ventes.csv", CSV, "text/csv")}, data={"question": "Analyse"})

    assert response.status_code == 200
    body = response.json()
    assert body["report"] == "## Synthèse"
    assert body["steps"][0]["tool_name"] == "dataset_overview"
    chart_url = body["charts"][0]
    assert chart_url.endswith("chart_1.png")
    assert client.get(chart_url).status_code == 200


def test_analyze_returns_501_while_agent_loop_is_not_implemented(client, monkeypatch):
    def not_implemented(*args, **kwargs):
        raise NotImplementedError("à implémenter")

    monkeypatch.setattr(api, "run_agent", not_implemented)
    response = client.post("/analyze", files={"file": ("ventes.csv", CSV, "text/csv")})
    assert response.status_code == 501


def test_invalid_csv_returns_400(client):
    response = client.post("/analyze", files={"file": ("vide.csv", b"", "text/csv")})
    assert response.status_code == 400


def test_chart_path_traversal_is_blocked(client):
    assert client.get("/charts/..%2F..%2Fetc/passwd").status_code == 404


def test_missing_api_key_returns_503(tmp_path):
    api.app.dependency_overrides[get_settings] = lambda: Settings(ds_agent_provider="gemini", gemini_api_key=None, ds_agent_output_dir=tmp_path)
    try:
        response = TestClient(api.app).post("/analyze", files={"file": ("v.csv", CSV, "text/csv")})
        assert response.status_code == 503
    finally:
        api.app.dependency_overrides.clear()
