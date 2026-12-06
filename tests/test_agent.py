"""Tests de spécification de la boucle d'agent (ds_agent/agent.py).

    pytest -m agent -v

Ils utilisent un faux LLM (ScriptedChatModel, dans conftest.py) qui renvoie des réponses
écrites à l'avance : pas besoin de clé API, et on peut vérifier exactement ce que la
boucle envoie au modèle (messages, identifiants d'appels, erreurs, limite d'étapes).
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ds_agent.agent import MAX_STEPS_REPORT, run_agent
from tests.conftest import tool_call

pytestmark = pytest.mark.agent


def test_direct_answer_without_tools(session, scripted_llm):
    llm = scripted_llm([AIMessage(content="Synthèse directe")])

    result = run_agent("Résume", session, llm)

    assert result.report == "Synthèse directe"
    assert result.steps == []
    assert result.stopped_early is False


def test_tools_are_bound_and_conversation_starts_correctly(session, scripted_llm):
    llm = scripted_llm([AIMessage(content="ok")])

    run_agent("Quelle ville vend le plus ?", session, llm)

    assert llm.bound_tools is not None, "Les outils doivent être donnés au LLM avec bind_tools"
    assert {t.name for t in llm.bound_tools} >= {"dataset_overview", "run_pandas", "make_chart"}
    first_call = llm.calls[0]
    assert isinstance(first_call[0], SystemMessage)
    assert isinstance(first_call[1], HumanMessage)
    assert "Quelle ville vend le plus ?" in first_call[1].content


def test_one_tool_call_then_final_answer(session, scripted_llm):
    llm = scripted_llm(
        [
            AIMessage(content="", tool_calls=[tool_call("dataset_overview", call_id="abc")]),
            AIMessage(content="## Synthèse finale"),
        ]
    )

    result = run_agent("Analyse", session, llm)

    assert result.report == "## Synthèse finale"
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_name == "dataset_overview" and step.error is False
    assert "6 lignes" in step.output

    # Au 2e appel, le LLM doit avoir reçu : système, question, sa demande d'outil, le résultat.
    second_call = llm.calls[1]
    assert isinstance(second_call[-2], AIMessage)
    tool_message = second_call[-1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.tool_call_id == "abc"
    assert "6 lignes" in tool_message.content


def test_several_tool_calls_in_one_message(session, scripted_llm):
    llm = scripted_llm(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("describe_column", {"column": "ventes"}, call_id="c1"),
                    tool_call("run_pandas", {"code": "df['ventes'].sum()"}, call_id="c2"),
                ],
            ),
            AIMessage(content="fin"),
        ]
    )

    result = run_agent("Analyse", session, llm)

    assert [s.tool_name for s in result.steps] == ["describe_column", "run_pandas"]
    tool_messages = [m for m in llm.calls[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["c1", "c2"]
    assert "655" in tool_messages[1].content


def test_tool_error_is_sent_back_to_the_llm(session, scripted_llm):
    llm = scripted_llm(
        [
            AIMessage(content="", tool_calls=[tool_call("describe_column", {"column": "prix"}, call_id="e1")]),
            AIMessage(content="", tool_calls=[tool_call("describe_column", {"column": "ventes"}, call_id="e2")]),
            AIMessage(content="corrigé"),
        ]
    )

    result = run_agent("Analyse", session, llm)

    assert result.report == "corrigé"
    assert result.steps[0].error is True
    assert result.steps[1].error is False
    error_message = llm.calls[1][-1]
    assert isinstance(error_message, ToolMessage)
    assert "Colonne inconnue" in error_message.content


def test_unknown_tool_is_handled(session, scripted_llm):
    llm = scripted_llm(
        [
            AIMessage(content="", tool_calls=[tool_call("supprimer_les_donnees", call_id="x")]),
            AIMessage(content="ok"),
        ]
    )

    result = run_agent("Analyse", session, llm)

    assert result.steps[0].error is True
    assert result.report == "ok"
    assert isinstance(llm.calls[1][-1], ToolMessage)


def test_stops_after_max_steps(session, scripted_llm):
    looping = AIMessage(content="", tool_calls=[tool_call("dataset_overview")])
    llm = scripted_llm([looping], repeat_last=True)

    result = run_agent("Analyse", session, llm, max_steps=3)

    assert len(llm.calls) == 3
    assert result.stopped_early is True
    assert result.report == MAX_STEPS_REPORT


def test_charts_are_returned(session, scripted_llm):
    llm = scripted_llm(
        [
            AIMessage(content="", tool_calls=[tool_call("make_chart", {"kind": "histogram", "x": "ventes"})]),
            AIMessage(content="fin"),
        ]
    )

    result = run_agent("Analyse", session, llm)

    assert len(result.charts) == 1
    assert result.charts[0].exists()


def test_report_is_text_when_content_is_a_list_of_blocks(session, scripted_llm):
    # Avec Gemini, la réponse finale arrive en liste de blocs (le texte + la thought signature).
    llm = scripted_llm(
        [AIMessage(content=[{"type": "text", "text": "Synthèse directe", "extras": {"signature": "abc"}}])]
    )

    result = run_agent("Résume", session, llm)

    assert result.report == "Synthèse directe"
