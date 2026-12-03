# Exercice : écrire la boucle de l'agent

> ✅ **Exercice terminé** : la boucle est dans [`ds_agent/agent.py`](../ds_agent/agent.py) et les 8 tests passent.
> Ce document reste comme trace de la démarche et des questions d'entretien associées.

Tout le projet est prêt sauf `run_agent` dans [`ds_agent/agent.py`](../ds_agent/agent.py).
C'est volontaire : c'est la partie qu'on te demandera d'expliquer en entretien, donc c'est
toi qui l'écris. Compte 30 à 60 lignes de code.

**Objectif :** `pytest -m agent -v` doit passer au vert (8 tests).

---

## 1. Le principe d'un agent avec outils

Un LLM ne sait que produire du texte. Le *tool calling* lui permet de répondre, au lieu
d'un texte, par une **demande d'appel d'outil** structurée :

```python
AIMessage(content="", tool_calls=[{"name": "describe_column", "args": {"column": "ventes"}, "id": "call_42"}])
```

Le LLM n'exécute rien lui-même. C'est **ton code** qui :

1. lit cette demande ;
2. exécute la vraie fonction Python ;
3. renvoie le résultat au LLM dans un `ToolMessage` portant le même `id` ;
4. rappelle le LLM avec tout l'historique pour qu'il décide de la suite.

On répète jusqu'à ce que le LLM réponde sans `tool_calls` : c'est sa réponse finale.
C'est ce qu'on appelle la boucle **ReAct** (*Reason + Act*).

```
            ┌──────────────────────────────────────────────┐
            │                                              │
 question → LLM ──tool_calls?──oui──→ exécuter les outils ──┘
               │                     (ToolMessage par appel)
               non
               ↓
          synthèse finale
```

Le LLM est **sans mémoire** : à chaque appel, tu lui renvoies *toute* la conversation
(`messages`). C'est la liste `messages` qui fait office de mémoire de travail.

## 2. Les briques déjà disponibles

| Élément | Où | Rôle |
|---|---|---|
| `build_tools(session)` | `tools.py` | Liste des outils LangChain (déjà appelée en haut de `run_agent`) |
| `tools_by_name` | `agent.py` | Dictionnaire nom → outil, pour retrouver l'outil demandé |
| `tool.invoke(args)` | LangChain | Valide les arguments avec le schéma Pydantic puis exécute la fonction |
| `build_system_prompt(session)` | `agent.py` | Prompt système |
| `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage` | `langchain_core.messages` | Les messages de la conversation |
| `AgentStep`, `AgentResult` | `agent.py` | Ce que tu dois renvoyer |

## 3. Étapes guidées

**Étape 1 — donner les outils au modèle.** `llm.bind_tools(tools)` renvoie un nouveau
modèle qui connaît les schémas des outils. C'est *ce* modèle qu'il faut appeler ensuite.

**Étape 2 — la conversation initiale.** Une liste avec un `SystemMessage` puis un
`HumanMessage` contenant la question.

**Étape 3 — la boucle.** Une boucle `for` bornée par `max_steps` (jamais de `while True`
avec un LLM : il peut tourner en rond et te coûter cher).
- Appelle le modèle, ajoute sa réponse à `messages`.
- Si `réponse.tool_calls` est vide → renvoie l'`AgentResult` (rapport = `réponse.content`,
  graphiques = `session.chart_paths`).
- Sinon, pour **chaque** `tool_call` (il peut y en avoir plusieurs dans un même message) :
  exécute, ajoute le `ToolMessage`, enregistre un `AgentStep`.

**Étape 4 — les erreurs.** Deux cas à gérer sans planter :
- le LLM demande un outil qui n'existe pas (ça arrive, les LLM hallucinent aussi des noms d'outils) ;
- l'outil lève une exception (colonne inconnue, code pandas invalide…).

Dans les deux cas, renvoie le message d'erreur au LLM dans le `ToolMessage` : il le lira
et corrigera souvent son appel tout seul. C'est une des forces des agents.

**Étape 5 — la limite.** Si la boucle se termine sans réponse finale, renvoie
`MAX_STEPS_REPORT` avec `stopped_early=True`.

## 4. Indices (à lire seulement si tu bloques)

<details>
<summary>Indice 1 : à quoi ressemble un tool_call ?</summary>

C'est un dict : `call["name"]`, `call["args"]` (dict d'arguments) et `call["id"]`.
</details>

<details>
<summary>Indice 2 : pourquoi le tool_call_id est indispensable ?</summary>

Quand le LLM demande plusieurs outils d'un coup, l'API OpenAI exige un `ToolMessage` par
appel, chacun avec l'`id` correspondant. Sans ça, l'appel suivant est rejeté (erreur 400).
</details>

<details>
<summary>Indice 3 : quelle exception attraper ?</summary>

Les outils lèvent des `ValueError`, `KeyError`, des erreurs pandas… Attraper `Exception`
est ici justifié : on ne veut pas qu'une erreur d'outil arrête l'agent. Mets le message
d'erreur (`str(exc)`) dans le `ToolMessage`.
</details>

## 5. Tester

```bash
pytest -m agent -v                # tes tests
pytest                            # tout le projet
python -m ds_agent examples/velos.csv -d examples/velos_dictionnaire.md -v   # en vrai (clé Gemini gratuite ou Ollama, voir .env.example)
```


## 6. Pour aller plus loin (et avoir des choses à raconter)

- **Évaluation** : le jeu `examples/velos.csv` contient des effets plantés exprès (météo,
  semaine/week-end, stations, valeurs -40 à exclure). Écris un script qui lance l'agent
  plusieurs fois et mesure combien de ces effets il retrouve. C'est exactement le genre de
  rigueur que les recruteurs cherchent.
- **Coût et traçabilité** : additionne `response.usage_metadata` à chaque appel pour
  afficher le nombre de tokens consommés par analyse.
- **Streaming** : renvoyer les étapes au fil de l'eau (Server-Sent Events) dans l'API.
- **LangGraph** : réécrire la boucle avec LangGraph et comparer les deux approches.

## 7. Questions d'entretien à préparer

1. Pourquoi renvoyer l'erreur d'un outil au LLM plutôt que lever l'exception ?
2. Pourquoi borner le nombre d'étapes ? Que se passe-t-il sinon ?
3. Pourquoi le DataFrame n'est-il jamais envoyé au LLM en entier ?
4. Le bac à sable `run_pandas` est-il sûr ? Que faudrait-il en production ?
5. Pourquoi un TF-IDF suffit-il ici pour le RAG ? Quand passer à une base vectorielle ?
6. Comment évaluer qu'un agent fait une « bonne » analyse ?
7. Quelle différence entre cette boucle écrite à la main et un framework comme LangGraph ?
