README.md : Le rôle de ce fichier est d'expliquer l'objectif du projet, son fonctionnement et son utilisaiton de manière claire. C'est LE fichier à lire lorsqu'on récupère le projet pour la première fois.

docs/EXERCICE.md : Le rôle de ce fichier est d'expliquer l'exercice précis à réaliser (tout le code est fait, il ne reste plus qu'à faire run_agent). Il permet aussi d'expliquer le fonctionnement d'un agent avec outil. Il nous donne également les étapes guidées ainsi que des indices et tests à réaliser.

ds_agent/agent.py : Le fichier dans lequel je dois faire ma partie (run_agent).

ds_agent/tools.py : Fichier dans lequel on retrouvera tous les outils que le LLM pourra appeler afin de répondre à la demande. On retrouvera également des classes pour structurer correctement les appels aux outils.

tests/conftest.py : Le faux modèle (de sorte à ne pas avoir à utiliser un vrai modèle pour le moment - on le rajoutera plus tard).

tests/test_agent.py : Tous les tests de spécification pour notre boucle d'agent (pour le moment les tests utilisent le faux modèle).