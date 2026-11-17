"""Boucle de l'agent — LA PARTIE À ÉCRIRE PAR TOI.

Tout le reste du projet (outils, RAG, API, Docker, tests) est prêt. Ici, il manque le
cœur : la boucle qui fait dialoguer le LLM et les outils.

Lis docs/EXERCICE.md avant de commencer : il explique le principe et donne les indices.
Les tests de tests/test_agent.py décrivent précisément le comportement attendu :

    pytest -m agent -v

Quand ils passent tous, l'agent fonctionne aussi en vrai (API, CLI) avec ChatOpenAI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ds_agent.session import DataSession
from ds_agent.tools import build_tools

# Messages LangChain dont tu auras besoin (déjà importés pour toi) :
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: F401

DEFAULT_QUESTION = (
    "Fais une analyse exploratoire complète de ce jeu de données et dégage les "
    "enseignements principaux."
)

MAX_STEPS_REPORT = "Analyse interrompue : nombre maximal d'étapes atteint avant la synthèse finale."


@dataclass
class AgentStep:
    """Un appel d'outil effectué par l'agent."""

    tool_name: str
    tool_args: dict[str, Any]
    output: str
    error: bool = False


@dataclass
class AgentResult:
    report: str
    steps: list[AgentStep] = field(default_factory=list)
    charts: list[Path] = field(default_factory=list)
    stopped_early: bool = False


def build_system_prompt(session: DataSession) -> str:
    """Prompt système (fourni). Tu peux l'améliorer, c'est même conseillé."""
    has_dictionary = session.retriever is not None
    return f"""Tu es un data scientist rigoureux. Tu analyses le fichier « {session.dataset_name} » \
chargé dans un DataFrame pandas, uniquement à l'aide des outils fournis.

Méthode :
1. Commence par `dataset_overview` pour comprendre la structure des données.
2. {"Consulte `search_data_dictionary` pour comprendre le sens des colonnes avant de les interpréter." if has_dictionary else "Aucun dictionnaire de données n'est disponible : reste prudent sur l'interprétation des colonnes."}
3. Approfondis avec `describe_column`, `run_pandas` et `make_chart` (2 à 4 graphiques utiles, pas plus).
4. Si un outil renvoie une erreur, lis-la et corrige ton appel.
5. Termine par une synthèse en français, en markdown, SANS appeler d'outil :
   - ## Données : ce que contient le fichier, qualité des données ;
   - ## Enseignements : 3 à 6 constats chiffrés ;
   - ## Limites et pistes : ce qu'il faudrait vérifier ou approfondir.

Ne jamais inventer de chiffre : chaque chiffre de la synthèse doit venir d'un résultat d'outil."""


def run_agent(
    question: str,
    session: DataSession,
    llm,
    max_steps: int = 12,
) -> AgentResult:
    """Fait tourner l'agent jusqu'à sa réponse finale.

    Contrat (vérifié par tests/test_agent.py) :

    - `llm` est un modèle de chat LangChain (ex. ChatOpenAI). On lui donne les outils avec
      `llm.bind_tools(tools)`, puis on l'appelle avec `.invoke(messages)` qui renvoie un AIMessage.
    - La conversation commence par un SystemMessage (build_system_prompt) puis un HumanMessage
      contenant la question.
    - Tant que l'AIMessage contient des `tool_calls`, on exécute chaque outil demandé et on
      renvoie son résultat au LLM dans un ToolMessage (avec le bon `tool_call_id`).
    - Si un outil lève une exception, ou si le LLM demande un outil qui n'existe pas, on ne
      plante pas : on renvoie le message d'erreur au LLM dans le ToolMessage, et l'étape est
      enregistrée avec `error=True`.
    - Chaque appel d'outil exécuté donne un AgentStep dans `result.steps`.
    - Quand l'AIMessage ne contient plus de `tool_calls`, son contenu est la synthèse : `report`.
    - `max_steps` limite le nombre d'appels au LLM. Si la limite est atteinte sans synthèse,
      on renvoie `report=MAX_STEPS_REPORT` et `stopped_early=True`.
    - `result.charts` contient les graphiques produits (`session.chart_paths`).
    """
    tools = build_tools(session)
    tools_by_name = {tool.name: tool for tool in tools}

    # TODO(Baptiste) 1 : donner les outils au LLM (bind_tools).

    # TODO(Baptiste) 2 : construire la liste de messages initiale (système + question).

    # TODO(Baptiste) 3 : la boucle, au plus `max_steps` appels au LLM :
    #   a. appeler le LLM avec tout l'historique et ajouter sa réponse à l'historique ;
    #   b. pas de tool_calls → c'est la synthèse finale, on renvoie l'AgentResult ;
    #   c. sinon, pour chaque tool_call (un dict avec "name", "args", "id") :
    #        - retrouver l'outil dans tools_by_name et l'exécuter avec tool.invoke(args) ;
    #        - gérer les erreurs (outil inconnu, exception) sans faire planter l'agent ;
    #        - ajouter un ToolMessage(content=..., tool_call_id=...) à l'historique ;
    #        - enregistrer un AgentStep.

    # TODO(Baptiste) 4 : si on sort de la boucle sans synthèse → MAX_STEPS_REPORT, stopped_early=True.

    raise NotImplementedError("La boucle de l'agent est à implémenter : voir docs/EXERCICE.md")
