"""Exécution contrôlée de code pandas écrit par le LLM.

Le LLM peut écrire de courts extraits pandas pour interroger le DataFrame `df`.
On applique une liste blanche simple (pas d'import, pas d'attributs « dunder »,
pas de fonctions dangereuses) et des builtins réduits.

⚠️ Ce n'est PAS un vrai bac à sable de sécurité : un code Python malveillant peut
toujours trouver des contournements. La vraie protection, c'est l'exécution dans un
conteneur Docker isolé, sans secrets montés. À garder en tête (et à savoir expliquer
en entretien).
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
from typing import Any

import numpy as np
import pandas as pd

MAX_OUTPUT_CHARS = 4000

FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "input", "breakpoint", "help",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "__import__", "exit", "quit", "memoryview",
}

SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
        "int", "isinstance", "len", "list", "map", "max", "min", "print",
        "range", "repr", "reversed", "round", "set", "sorted", "str", "sum",
        "tuple", "zip", "True", "False", "None",
    )
}


class UnsafeCodeError(ValueError):
    """Le code contient une construction interdite."""


def check_code(code: str) -> ast.Module:
    """Analyse le code et lève UnsafeCodeError s'il contient une construction interdite."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Erreur de syntaxe : {exc.msg} (ligne {exc.lineno})") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("Les imports sont interdits : `pd`, `np` et `df` sont déjà disponibles.")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Lambda, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith,
                             ast.Try, ast.While)):
            raise UnsafeCodeError(f"Construction non autorisée : {type(node).__name__}.")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise UnsafeCodeError(f"Nom interdit : `{node.id}`.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeCodeError(f"Accès à un attribut privé interdit : `.{node.attr}`.")
    return tree


def _format_result(value: Any) -> str:
    if isinstance(value, pd.DataFrame):
        return value.to_string(max_rows=30, max_cols=20)
    if isinstance(value, pd.Series):
        return value.to_string(max_rows=30)
    return repr(value)


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n… (sortie tronquée, {len(text)} caractères au total)"


def run_pandas_code(code: str, df: pd.DataFrame) -> str:
    """Exécute `code` avec `df`, `pd` et `np` disponibles et renvoie la sortie texte.

    Si la dernière instruction est une expression, sa valeur est affichée (comme dans un notebook).
    Le DataFrame d'origine n'est jamais modifié : le code travaille sur une copie.
    """
    tree = check_code(code)

    namespace: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "df": df.copy(),
        "pd": pd,
        "np": np,
    }

    last_expr = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(tree.body.pop().value)

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        exec(compile(tree, "<agent>", "exec"), namespace)  # noqa: S102 - voir l'avertissement du module
        result = eval(compile(last_expr, "<agent>", "eval"), namespace) if last_expr else None  # noqa: S307

    output = stdout.getvalue()
    if result is not None:
        output += _format_result(result)
    return _truncate(output.strip() or "(aucune sortie : termine ton code par une expression ou utilise print())")
