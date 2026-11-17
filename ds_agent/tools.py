"""Outils mis à disposition du LLM.

Chaque outil est une fonction Python décrite par un nom, une description et un schéma
d'arguments (Pydantic). C'est ce schéma que le LLM voit pour décider quel outil appeler
et avec quels arguments.

Les outils sont construits par `build_tools(session)` : ils « capturent » la session
(le DataFrame, le dossier des graphiques…) dans une closure, ce qui évite de faire
passer le DataFrame par le LLM.

Convention : en cas de problème, un outil LÈVE une exception avec un message clair.
C'est à la boucle d'agent de l'attraper et de renvoyer l'erreur au LLM pour qu'il se corrige.
"""

from __future__ import annotations

from typing import Literal

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on écrit des PNG
import matplotlib.pyplot as plt
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ds_agent.sandbox import run_pandas_code
from ds_agent.session import DataSession

ChartKind = Literal["histogram", "bar", "scatter", "line", "box"]


class RunPandasArgs(BaseModel):
    code: str = Field(
        description=(
            "Code Python/pandas court. Le DataFrame s'appelle `df`, `pd` et `np` sont disponibles. "
            "Pas d'import. La valeur de la dernière expression est renvoyée."
        )
    )


class DescribeColumnArgs(BaseModel):
    column: str = Field(description="Nom exact de la colonne à décrire.")


class MakeChartArgs(BaseModel):
    kind: ChartKind = Field(description="Type de graphique.")
    x: str = Field(description="Colonne en abscisse (ou colonne étudiée pour histogram/box/bar).")
    y: str | None = Field(default=None, description="Colonne en ordonnée (scatter/line ; optionnelle pour bar et box).")
    title: str = Field(default="", description="Titre du graphique.")


class SearchDictionaryArgs(BaseModel):
    query: str = Field(description="Question ou mots-clés à rechercher dans le dictionnaire de données.")


def build_tools(session: DataSession) -> list[BaseTool]:
    df = session.df

    def _check_column(name: str) -> None:
        if name not in df.columns:
            raise ValueError(f"Colonne inconnue : '{name}'. Colonnes disponibles : {list(df.columns)}")

    def dataset_overview() -> str:
        """Vue d'ensemble du jeu de données : taille, types, valeurs manquantes, aperçu des premières lignes."""
        missing = df.isna().sum()
        lines = [
            f"Fichier : {session.dataset_name}",
            f"Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes",
            "",
            "Colonnes (type, valeurs manquantes, nb de valeurs distinctes) :",
        ]
        for col in df.columns:
            lines.append(
                f"- {col} : {df[col].dtype}, {int(missing[col])} manquantes "
                f"({missing[col] / len(df):.1%}), {df[col].nunique(dropna=True)} distinctes"
            )
        lines += ["", "Aperçu :", df.head(5).to_string(max_cols=20)]
        return "\n".join(lines)

    def describe_column(column: str) -> str:
        _check_column(column)
        s = df[column]
        header = f"Colonne '{column}' ({s.dtype}) — {int(s.isna().sum())} valeurs manquantes sur {len(s)}"
        if s.dtype.kind in "biuf":
            return f"{header}\n{s.describe().to_string()}\nAsymétrie : {s.skew():.3f}"
        top = s.value_counts(dropna=True).head(15)
        return f"{header}\n{s.nunique()} valeurs distinctes. Les plus fréquentes :\n{top.to_string()}"

    def run_pandas(code: str) -> str:
        return run_pandas_code(code, df)

    def make_chart(kind: ChartKind, x: str, y: str | None = None, title: str = "") -> str:
        _check_column(x)
        if y is not None:
            _check_column(y)
        if kind in ("scatter", "line") and y is None:
            raise ValueError(f"Le graphique '{kind}' nécessite une colonne y.")

        fig, ax = plt.subplots(figsize=(8, 5))
        try:
            if kind == "histogram":
                df[x].dropna().plot.hist(ax=ax, bins=30)
                ax.set_xlabel(x)
            elif kind == "box":
                if y is None:
                    df[[x]].plot.box(ax=ax)
                else:
                    df.boxplot(column=y, by=x, ax=ax)
                    fig.suptitle("")
            elif kind == "bar":
                data = df[x].value_counts().head(20) if y is None else df.groupby(x)[y].mean().sort_values().tail(20)
                data.plot.bar(ax=ax)
                ax.set_ylabel("effectif" if y is None else f"moyenne de {y}")
            elif kind == "scatter":
                df.plot.scatter(x=x, y=y, ax=ax, alpha=0.5)
            elif kind == "line":
                df.sort_values(x).plot.line(x=x, y=y, ax=ax)
            ax.set_title(title or f"{kind} — {x}" + (f" / {y}" if y else ""))
            fig.tight_layout()
            path = session.next_chart_path()
            fig.savefig(path, dpi=110)
        finally:
            plt.close(fig)

        session.chart_paths.append(path)
        return f"Graphique enregistré : {path.name}"

    def search_data_dictionary(query: str) -> str:
        if session.retriever is None:
            return "Aucun dictionnaire de données n'a été fourni pour ce jeu de données."
        passages = session.retriever.search(query, k=3)
        if not passages:
            return "Aucun passage pertinent trouvé dans le dictionnaire de données."
        return "\n\n---\n\n".join(f"[score {p.score:.2f}]\n{p.text}" for p in passages)

    return [
        StructuredTool.from_function(
            dataset_overview,
            name="dataset_overview",
            description="Vue d'ensemble du jeu de données : dimensions, types, valeurs manquantes, premières lignes. À appeler en premier.",
        ),
        StructuredTool.from_function(
            describe_column,
            name="describe_column",
            description="Statistiques descriptives d'une colonne (numérique ou catégorielle).",
            args_schema=DescribeColumnArgs,
        ),
        StructuredTool.from_function(
            run_pandas,
            name="run_pandas",
            description=(
                "Exécute un court code pandas sur le DataFrame `df` (corrélations, agrégations, filtres…) "
                "et renvoie le résultat texte."
            ),
            args_schema=RunPandasArgs,
        ),
        StructuredTool.from_function(
            make_chart,
            name="make_chart",
            description="Crée un graphique (histogram, bar, scatter, line, box) et l'enregistre en PNG.",
            args_schema=MakeChartArgs,
        ),
        StructuredTool.from_function(
            search_data_dictionary,
            name="search_data_dictionary",
            description=(
                "Recherche dans le dictionnaire de données (signification des colonnes, unités, règles métier). "
                "À utiliser avant d'interpréter une colonne dont le sens n'est pas évident."
            ),
            args_schema=SearchDictionaryArgs,
        ),
    ]
