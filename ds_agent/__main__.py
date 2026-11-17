"""Ligne de commande : python -m ds_agent donnees.csv -q "Ma question" [-d dictionnaire.md]"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from ds_agent.agent import DEFAULT_QUESTION, run_agent
from ds_agent.config import get_settings
from ds_agent.llm import MissingAPIKeyError, get_embeddings, get_llm
from ds_agent.session import DataSession


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ds-agent", description="Analyse autonome d'un CSV par un agent LLM.")
    parser.add_argument("csv", type=Path, help="Fichier CSV à analyser")
    parser.add_argument("-q", "--question", default=DEFAULT_QUESTION, help="Question posée à l'agent")
    parser.add_argument("-d", "--dictionary", type=Path, help="Dictionnaire de données (.md/.txt)")
    parser.add_argument("-o", "--output", type=Path, help="Dossier de sortie (graphiques + rapport)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Affiche chaque appel d'outil")
    args = parser.parse_args(argv)

    settings = get_settings()
    output_dir = args.output or settings.ds_agent_output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")

    try:
        llm = get_llm(settings)
        embeddings = get_embeddings(settings)
    except MissingAPIKeyError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    dictionary_text = args.dictionary.read_text(encoding="utf-8") if args.dictionary else None
    session = DataSession.from_csv(args.csv, output_dir, dictionary_text=dictionary_text, embeddings=embeddings)

    result = run_agent(args.question, session, llm, max_steps=settings.ds_agent_max_steps)

    if args.verbose:
        for i, step in enumerate(result.steps, 1):
            status = "ERREUR" if step.error else "ok"
            print(f"[{i}] {step.tool_name}({step.tool_args}) → {status}", file=sys.stderr)

    report_path = Path(output_dir) / "rapport.md"
    report_path.write_text(result.report, encoding="utf-8")
    print(result.report)
    print(f"\nRapport : {report_path} | Graphiques : {len(result.charts)} dans {output_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
