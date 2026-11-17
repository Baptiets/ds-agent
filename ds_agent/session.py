"""État d'une analyse : le DataFrame, le dossier des graphiques et le dictionnaire de données."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ds_agent.rag import Retriever, build_retriever


@dataclass
class DataSession:
    df: pd.DataFrame
    output_dir: Path
    dataset_name: str = "dataset.csv"
    retriever: Retriever | None = None
    chart_paths: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def next_chart_path(self) -> Path:
        return self.output_dir / f"chart_{len(self.chart_paths) + 1}.png"

    @classmethod
    def from_csv(
        cls,
        source: str | Path | bytes,
        output_dir: str | Path,
        dataset_name: str | None = None,
        dictionary_text: str | None = None,
        embeddings=None,
    ) -> "DataSession":
        """Charge un CSV (chemin ou contenu brut) et prépare la session.

        Le séparateur (`,` ou `;`) est détecté automatiquement.
        """
        if isinstance(source, bytes):
            df = pd.read_csv(io.BytesIO(source), sep=None, engine="python")
            name = dataset_name or "dataset.csv"
        else:
            df = pd.read_csv(source, sep=None, engine="python")
            name = dataset_name or Path(source).name

        if df.empty or df.shape[1] == 0:
            raise ValueError("Le CSV est vide ou illisible.")

        retriever = build_retriever(dictionary_text, embeddings) if dictionary_text else None
        return cls(df=df, output_dir=Path(output_dir), dataset_name=name, retriever=retriever)
