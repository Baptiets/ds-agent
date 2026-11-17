from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from ds_agent.session import DataSession

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ville": ["Rennes", "Nantes", "Rennes", "Caen", "Nantes", "Rennes"],
            "temperature": [12.0, 14.5, None, 10.0, 15.0, 11.5],
            "ventes": [100, 150, 90, 60, 160, 95],
        }
    )


@pytest.fixture
def session(small_df, tmp_path) -> DataSession:
    return DataSession(df=small_df, output_dir=tmp_path / "charts", dataset_name="test.csv")


@pytest.fixture
def example_session(tmp_path) -> DataSession:
    return DataSession.from_csv(
        EXAMPLES / "velos.csv",
        tmp_path / "charts",
        dictionary_text=(EXAMPLES / "velos_dictionnaire.md").read_text(encoding="utf-8"),
    )


def tool_call(name: str, args: dict | None = None, call_id: str = "call_1") -> dict:
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


class ScriptedChatModel:
    """Faux LLM pour les tests : renvoie des réponses écrites à l'avance.

    Il se comporte comme un modèle de chat LangChain pour ce dont l'agent a besoin :
    `bind_tools(tools)` puis `invoke(messages)`. Il garde une copie des messages reçus
    à chaque appel pour qu'on puisse vérifier ce que la boucle lui a envoyé.
    """

    def __init__(self, responses: list[AIMessage], repeat_last: bool = False):
        self.responses = list(responses)
        self.repeat_last = repeat_last
        self.calls: list[list] = []
        self.bound_tools: list | None = None

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages, **kwargs) -> AIMessage:
        self.calls.append(list(messages))
        if self.repeat_last and len(self.responses) == 1:
            return self.responses[0]
        if not self.responses:
            raise AssertionError("Le faux LLM a été appelé plus de fois que prévu par le test.")
        return self.responses.pop(0)


@pytest.fixture
def scripted_llm():
    return ScriptedChatModel
