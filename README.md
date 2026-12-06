# ds-agent — un agent data scientist

Tu envoies un fichier CSV, un agent LLM l'analyse **tout seul** en choisissant ses outils
(statistiques, code pandas, graphiques, recherche dans la documentation des données), puis
rédige une synthèse chiffrée en markdown.

![CI](https://github.com/Baptiets/ds-agent/actions/workflows/ci.yml/badge.svg)

**Stack :** Python · LangChain · LLM avec tool calling (Gemini, Qwen local via Ollama ou OpenAI) · RAG (TF-IDF ou embeddings) ·
FastAPI · Docker · pytest · GitHub Actions

## État du projet

| Brique | État |
|---|---|
| Outils de l'agent (5 outils LangChain) | ✅ |
| Exécution contrôlée du code pandas | ✅ |
| RAG sur le dictionnaire de données | ✅ |
| API FastAPI + ligne de commande | ✅ |
| Docker + CI | ✅ |
| Boucle de l'agent (`ds_agent/agent.py`) et ses tests de spécification | ✅ |
| Premier lancement sur données réelles (Gemini) | ✅ — voir [Exemple de résultat](#exemple-de-résultat) |
| Affichage des étapes en direct, robustesse aux erreurs du modèle, outil supplémentaire | 🚧 en cours |
| Évaluation chiffrée, suivi des expériences (MLflow) | 📋 prévu |
| Version LangGraph de la boucle et comparaison | 📋 prévu |

## Fonctionnement

```mermaid
flowchart LR
    U[CSV + question] --> API[FastAPI / CLI]
    API --> S[DataSession<br/>DataFrame + dictionnaire]
    S --> A[Boucle d'agent]
    A <-->|tool calling| L[LLM<br/>Gemini / Ollama / OpenAI]
    A --> T1[dataset_overview]
    A --> T2[describe_column]
    A --> T3[run_pandas]
    A --> T4[make_chart]
    A --> T5[search_data_dictionary]
    T5 --> R[(RAG<br/>TF-IDF / embeddings)]
    A --> O[Synthèse markdown<br/>+ graphiques PNG]
```

L'agent suit une boucle **ReAct** : le LLM demande un outil, le code l'exécute et lui
renvoie le résultat, jusqu'à ce que le LLM rédige sa synthèse. Le DataFrame n'est jamais
envoyé au LLM : seuls les résultats des outils (résumés, tronqués) le sont.

| Outil | Rôle |
|---|---|
| `dataset_overview` | Dimensions, types, valeurs manquantes, aperçu |
| `describe_column` | Statistiques d'une colonne numérique ou catégorielle |
| `run_pandas` | Code pandas écrit par le LLM, exécuté avec une liste blanche (pas d'import, pas d'attributs privés…) |
| `make_chart` | Histogramme, barres, nuage de points, courbe, boîte à moustaches → PNG |
| `search_data_dictionary` | Recherche dans la documentation des colonnes (RAG) |

## Exemple de résultat

Analyse de `examples/velos.csv` avec **Gemini 3.5 Flash-Lite** (offre gratuite), question par
défaut. Extrait de la synthèse produite par l'agent :

> **Disparité majeure selon les stations :** la station `Gare` est de loin la plus fréquentée
> avec 62 174 locations au total (170,3 locations/jour), suivie par `Campus` (128,9), `Centre`
> (100,0), `Parc` (73,3) et enfin `Port` (48,1).
>
> **Impact fort de la météo :** les journées ensoleillées génèrent en moyenne 121,0 locations
> par station et par jour, contre 105,1 par temps nuageux et seulement 55,7 par temps de pluie.
>
> **Corrélation positive entre température et fréquentation :** coefficient de 0,46.

Avant l'analyse, l'agent a lu le dictionnaire de données, repéré les 3 relevés de température
à -40 °C (codes d'erreur du capteur) et les 40 valeurs manquantes. Deux de ses appels à
`run_pandas` ont échoué : il a lu l'erreur et corrigé son code seul.

### Ce que l'agent a trouvé, comparé aux effets plantés

Le jeu d'exemple contient des effets connus (voir `examples/generate_example.py`). Tous les
chiffres de la synthèse ont été vérifiés par un script indépendant : ils sont exacts.

| Effet planté | Retrouvé ? |
|---|---|
| Moins de locations sous la pluie, plus au soleil | ✅ |
| Plus de locations quand il fait doux | ✅ (corrélation 0,46) |
| Volumes différents selon les stations | ✅ |
| Anomalies de capteur à -40 °C | ✅ détectées… mais pas exclues partout (voir le graphique) |
| Gare et Campus chutent le week-end, Parc et Port y doublent presque | ❌ seul l'écart global semaine / week-end est rapporté |
| Trajets bien plus longs le week-end (30 min contre 19 en semaine) | ❌ |

Un graphique produit par l'agent :

![Locations en fonction de la température](docs/images/chart_3.png)

Les trois points isolés à -40 °C montrent une limite : `make_chart` trace les données
brutes, même quand l'agent a écarté ces valeurs dans ses calculs.

Ce tableau est une première évaluation, faite à la main sur une exécution. La suite du
projet l'automatise sur plusieurs exécutions et plusieurs modèles.

## Démarrage

```bash
git clone https://github.com/Baptiets/ds-agent.git && cd ds-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # puis renseigne GEMINI_API_KEY (gratuite) ou choisis Ollama
```

### Choisir le modèle (gratuit)

Le fournisseur se choisit dans le `.env` avec `DS_AGENT_PROVIDER`, sans changer le code :

| Fournisseur | Coût | Configuration |
|---|---|---|
| `gemini` (défaut) | gratuit, avec limites de requêtes | clé sur [aistudio.google.com/apikey](https://aistudio.google.com/apikey) → `GEMINI_API_KEY` |
| `ollama` | gratuit, en local | installer [Ollama](https://ollama.com) puis `ollama pull qwen3:8b` |
| `openai` | payant | `OPENAI_API_KEY` |

### En ligne de commande

```bash
python -m ds_agent examples/velos.csv -d examples/velos_dictionnaire.md -v \
    -q "Qu'est-ce qui fait varier le nombre de locations ?"
```

La synthèse s'affiche et est enregistrée avec les graphiques dans `outputs/`.

### Via l'API

```bash
uvicorn ds_agent.api:app --reload
# ou : docker compose up --build
```

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@examples/velos.csv" \
  -F "dictionary=@examples/velos_dictionnaire.md" \
  -F "question=Qu'est-ce qui fait varier le nombre de locations ?"
```

Documentation interactive : <http://localhost:8000/docs>.

## Jeu de données d'exemple

`examples/velos.csv` (généré par `examples/generate_example.py`) simule un an de locations
de vélos sur 5 stations. Des effets y sont plantés volontairement (météo, semaine/week-end,
type de station, codes d'erreur capteur à -40 °C documentés dans le dictionnaire) : ils
servent à vérifier que l'agent trouve ce qu'il doit trouver.

## Tests

```bash
pytest                  # tout le projet, sans clé API
pytest -m agent -v      # seulement la spécification de la boucle d'agent (faux LLM)
```

Les tests de la boucle d'agent utilisent un faux LLM qui rejoue des réponses écrites à
l'avance : ils vérifient le contrat (messages envoyés, gestion des erreurs d'outils,
limite d'étapes) sans appel réseau.

## Choix techniques

- **Boucle d'agent écrite à la main** plutôt qu'un agent clé en main : chaque étape est
  visible et testable.
- **RAG sans base vectorielle** : pour quelques dizaines de passages, une similarité
  cosinus en NumPy suffit. TF-IDF par défaut (gratuit, hors ligne), embeddings OpenAI en option.
- **Sécurité** : la liste blanche de `run_pandas` filtre les erreurs courantes mais n'est
  pas un vrai bac à sable. L'isolation repose sur le conteneur (utilisateur non-root,
  système de fichiers en lecture seule, aucun secret monté hormis la clé API).

## Limites connues

Observées en lisant le déroulé des premières analyses réelles :

- **`run_pandas` repart de zéro à chaque appel** : une variable créée dans un appel
  (`df_clean`…) n'existe plus au suivant, et le modèle le découvre en se trompant.
- **Les règles du bac à sable ne sont pas annoncées au modèle** : `lambda`, `def`, `try`…
  sont refusés, ce qui coûte des étapes en essais et erreurs.
- **`make_chart` utilise les données brutes**, pas celles nettoyées par l'agent.
- **Le modèle ignore son budget d'étapes** : sur certaines exécutions, il explore jusqu'à la
  limite sans rédiger de synthèse.
- **Une panne du fournisseur du modèle (503, 429) interrompt l'analyse** et le travail déjà
  fait est perdu.

Chacune fait l'objet d'une amélioration en cours, mesurée avant / après.

## Comment ce projet a été construit

Projet d'apprentissage. L'infrastructure initiale (outils, RAG, API, Docker, CI) a été
générée avec un assistant IA. La boucle d'agent, ses évolutions et les tests associés sont
écrits par moi, guidés par des tests de spécification ; les observations et améliorations
de l'agent viennent de mes propres analyses de ses exécutions.

## Pistes

- Évaluation automatique : taux d'effets plantés retrouvés sur plusieurs exécutions et plusieurs modèles (Gemini, Qwen en local)
- Suivi des expériences, du coût (tokens) et des versions du prompt avec MLflow
- Streaming des étapes dans l'API
- Version LangGraph de la boucle et comparaison
