README.md : Le rôle de ce fichier est d'expliquer l'objectif du projet, son fonctionnement et son utilisaiton de manière claire. C'est LE fichier à lire lorsqu'on récupère le projet pour la première fois.

docs/EXERCICE.md : Le rôle de ce fichier est d'expliquer l'exercice précis à réaliser (tout le code est fait, il ne reste plus qu'à faire run_agent). Il permet aussi d'expliquer le fonctionnement d'un agent avec outil. Il nous donne également les étapes guidées ainsi que des indices et tests à réaliser.

ds_agent/agent.py : Le fichier dans lequel je dois faire ma partie (run_agent).

ds_agent/tools.py : Fichier dans lequel on retrouvera tous les outils que le LLM pourra appeler afin de répondre à la demande. On retrouvera également des classes pour structurer correctement les appels aux outils.

tests/conftest.py : Le faux modèle (de sorte à ne pas avoir à utiliser un vrai modèle pour le moment - on le rajoutera plus tard).

tests/test_agent.py : Tous les tests de spécification pour notre boucle d'agent (pour le moment les tests utilisent le faux modèle).


Les étapes [5] et [6] ont échoué parce que df_clean, créé à l'étape [4], n'existait plus : chaque appel à run_pandas repart de zéro, et seul df est disponible. Le modèle l'a compris et a tout refait à l'étape [7], mais ça lui a coûté deux étapes. Piste : le dire dans la description de l'outil, ou garder les variables d'un appel à l'autre.

Les graphiques utilisent les données brutes. make_chart ne connaît que df, donc le nuage de points de l'étape [10] contient probablement les -40 que l'agent avait pourtant écartés. Ouvre le graphique dans outputs/ pour vérifier : c'est exactement le genre de défaut qu'une évaluation doit attraper.

écrire le test avant la correction s'appelle le TDD (Test-Driven Development, développement piloté par les tests). Un test qui échoue d'abord prouve qu'il détecte vraiment le bug. Sinon, rien ne garantit qu'il teste quelque chose.