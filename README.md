<div align="center">

# yousFootML

**Prédire l'issue des matchs internationaux de football**

Analyse de 50 093 matchs internationaux (1872 → novembre 2026) et modèle de Machine Learning qui prédit
l'issue d'un match : **H** (victoire à domicile), **D** (nul) ou **A** (victoire à l'extérieur).

![Python](https://img.shields.io/badge/Python-3.9%2B-257de0?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-257de0?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-257de0?style=flat-square&logo=pandas&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-257de0?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-257de0?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-257de0?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-94%20passed-008a17?style=flat-square&logo=pytest&logoColor=white)
![Données](https://img.shields.io/badge/donn%C3%A9es-CC0-666666?style=flat-square)

**[Dashboard en ligne](https://yousfootml-dashboard.onrender.com)** · [API (Swagger)](https://yousfootml-api.onrender.com/docs)

<sub>Hébergé sur l'offre gratuite de Render : le premier chargement peut prendre ~30 s.</sub>

<img src="reports/figures/dashboard_predict.png" alt="Dashboard : prédiction d'un match" width="820">

</div>

## En bref

| Accuracy (test 2024-2026) | F1 macro | Référence naïve | Variables sans fuite | Tests |
|:---:|:---:|:---:|:---:|:---:|
| **58 à 61 %** | **0,533** | 47,6 % | **29** | **94** |

- 5 notebooks documentés, un par étape du sujet, exécutés de bout en bout ;
- 29 variables **sans fuite de données** (forme récente, moyennes de buts, classement Elo…), avec des tests
  qui le prouvent ;
- sur 2024-2026 (matchs jamais vus) : 58 à 61 % d'accuracy selon la version du modèle, contre 47,6 % pour la
  référence naïve ;
- les 4 bonus : script d'automatisation, API FastAPI, dashboard Streamlit, SQLite + Docker ;
- 94 tests (pytest), dont des tests d'intégration de l'API et du dashboard.

## Démarrage rapide

| Objectif | Commande |
|---|---|
| Tout lancer avec Docker | `docker compose up --build -d` → API http://localhost:8001/docs, dashboard http://localhost:8501 |
| Installer en local | `python -m venv .venv` puis `.venv\Scripts\activate` et `pip install -r requirements.txt` |
| Reproduire nettoyage + entraînement + évaluation | `python -m src.pipeline` |
| Lancer les tests | `python -m pytest` |

```text
data/raw ──► nettoyage ──► variables sans fuite ──► recherche d'hyperparamètres ──► models/*.joblib
             (étape 2)     (forme, buts, Elo)       (TimeSeriesSplit, F1 macro)          │
                 │                                                                       ├──► API FastAPI (8001)
                 └──► SQLite + requêtes SQL                                              └──► Dashboard Streamlit (8501)
```

---

## Sommaire

1. [Données](#données)
2. [Installation et exécution](#installation-et-exécution)
3. [Structure du projet](#structure-du-projet)
4. [Étapes 1 et 2 — Exploration et nettoyage](#étapes-1-et-2--exploration-et-nettoyage)
5. [Étape 3 — Analyse statistique](#étape-3--analyse-statistique)
6. [Étape 4 — Feature engineering et modèles](#étape-4--feature-engineering-et-modèles)
7. [Étape 5 — Évaluation et optimisation](#étape-5--évaluation-et-optimisation)
8. [Bonus](#bonus-1--automatisation-et-modèle-réutilisable)
9. [Tests](#tests)
10. [Traçabilité exigences → livrables](#traçabilité-exigences--livrables)
11. [Écarts assumés par rapport au sujet](#écarts-assumés-par-rapport-au-sujet)

---

## Données

- Source du sujet : [International Football Results — Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)
  (Mart Jürisoo, licence CC0).
- Miroir officiel de l'auteur, utilisé pour un téléchargement automatique sans compte Kaggle :
  [github.com/martj42/international_results](https://github.com/martj42/international_results).
  Version utilisée : matchs jusqu'au 17/11/2026.

## Installation et exécution

Python ≥ 3.9 (développé avec Python 3.13).

```powershell
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt

python -m src.download_data        # télécharge les 4 CSV dans data/raw/ (--force pour rafraîchir)
jupyter notebook                   # puis ouvrir les notebooks dans l'ordre
python -m pytest                   # lance les tests
```

| Étape du sujet | Notebook | Produit |
|---|---|---|
| 1. Importation et exploration | [`01_exploration.ipynb`](notebooks/01_exploration.ipynb) | |
| 2. Nettoyage et préparation | [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | `data/processed/results_clean.csv` |
| 3. Analyse statistique et visualisation | [`03_analysis.ipynb`](notebooks/03_analysis.ipynb) | `reports/figures/` |
| 4. Feature engineering et Machine Learning | [`04_machine_learning.ipynb`](notebooks/04_machine_learning.ipynb) | |
| 5. Évaluation et optimisation | [`05_evaluation.ipynb`](notebooks/05_evaluation.ipynb) | `models/` |

Les notebooks racontent la démarche et justifient chaque décision ; la logique est dans `src/`, testée et
réutilisée par le script, l'API et le dashboard. Le notebook 05 relance la recherche d'hyperparamètres
(environ 6 minutes).

## Structure du projet

```
app/dashboard.py        dashboard Streamlit
data/raw/               CSV bruts (téléchargés, non versionnés)
data/processed/         données nettoyées (versionnées)
models/                 modèles entraînés (joblib) et métriques (metrics.json)
notebooks/              un notebook par étape du sujet
reports/figures/        graphiques exportés
sql/queries.sql         requêtes SQL nommées
src/
  download_data.py      téléchargement du dataset
  preprocessing.py      nettoyage, colonnes result et total_goals            (étape 2)
  analysis.py           statistiques descriptives                           (étape 3)
  features.py           variables sans fuite, classement Elo, découpage     (étape 4)
  models.py             pipelines scikit-learn, espaces de recherche         (étapes 4-5)
  evaluation.py         métriques, matrice de confusion, importances         (étape 5)
  training.py           entraînement, sélection et évaluation                (bonus)
  pipeline.py           script de bout en bout                               (bonus)
  predict.py            prédiction d'un match à venir                        (bonus)
  api.py                API FastAPI                                          (bonus)
  dashboard_data.py     données du dashboard                                 (bonus)
  database.py           persistance SQLite                                   (bonus)
tests/                  tests pytest (94)
Dockerfile, docker-compose.yml
```

## Étapes 1 et 2 — Exploration et nettoyage

- 50 093 matchs, 9 colonnes, 337 équipes, 227 compétitions (36,5 % de matchs amicaux, 26,4 % sur terrain neutre).
- **Scores manquants** = matchs programmés non joués → supprimés (aucun dans la version du 17/11/2026 ; règle testée).
- **Doublons** : aucun doublon exact ; le seul doublon sur (date, équipes) correspond à deux matchs réels
  joués le même jour avec des scores différents → conservé.
- **Types** : date en `datetime`, `neutral` booléen (valeur inattendue → erreur explicite), scores entiers.
- **Scores aberrants** (règle de Tukey sur le total de buts, 835 matchs soit 1,7 %) : signalés dans
  `score_outlier` mais **conservés**, car ce sont des matchs réels (ex. Australie 31-0 Samoa américaines,
  record homologué).
- **Noms d'équipes** : `results.csv` utilise déjà le nom actuel de chaque équipe, aucune harmonisation nécessaire.
- Colonnes créées : `result` (H/D/A), `total_goals`, `goal_diff`, `year`.

---

## Étape 3 — Analyse statistique

| | |
|---|---|
| ![Issue des matchs selon le terrain](reports/figures/results_by_venue.png) | ![Buts par match](reports/figures/goals_per_match_by_year.png) |

- **Avantage du terrain :** 51 % de victoires à domicile contre 26 % à l'extérieur ; 44 % contre 34 % sur terrain neutre.
- **Le nul est minoritaire** (22,7 %) et presque indépendant du terrain : la classe la plus difficile à prédire.
- **Buts :** plus de 4 par match avant 1960, stable autour de 2,75 depuis 1990.
- **Équipes :** le Brésil compte le plus de victoires (676) ; l'Angleterre a marqué le plus de buts (2 420).
  Les compétitions entre petites sélections dépassent 4 buts par match.

## Étape 4 — Feature engineering et modèles

- **Variables (29), toutes calculées sur les matchs antérieurs uniquement :** victoires, nuls, défaites et
  moyennes de buts marqués / encaissés sur les 5 et 10 derniers matchs, nombre de matchs joués, classement Elo
  avant le match, écarts domicile − extérieur, terrain neutre, catégorie de compétition.
- **Découpage chronologique :** entraînement 2000-2023 (22 837 matchs), test 2024 → novembre 2026 (3 212 matchs).
  L'historique complet (depuis 1872) sert au calcul de la forme et de l'Elo.
- **Pipelines scikit-learn** (imputation, standardisation, one-hot) ajustés sur le train seulement.
- **Modèles :** régression logistique, arbre de décision, forêt aléatoire, gradient boosting, et une
  référence naïve (toujours « victoire à domicile »).

### Garanties anti-fuite (testées)

| Règle | Test |
|---|---|
| Les variables d'un match ne dépendent pas de son score ni des matchs suivants | `test_features_do_not_change_when_current_or_future_scores_change` |
| Fenêtres glissantes décalées (`shift(1)`) | `test_form_features_only_use_previous_matches` |
| Deux matchs d'une équipe le même jour ne se voient pas | `test_matches_on_the_same_day_do_not_see_each_other`, `test_elo_same_day_matches_use_ratings_from_start_of_day` |
| Aucun score final parmi les variables | `test_feature_columns_never_include_final_scores` |
| Découpage chronologique | `test_chronological_split` |
| Validation croisée chronologique (`TimeSeriesSplit`, jamais `KFold` mélangé) | `test_search_uses_time_series_split_and_f1_macro`, `test_time_series_folds_are_chronological` |
| Encodeur et scaler ajustés sur le train seulement | `test_preprocessing_is_fitted_on_training_data_only` |

Chaque garde-fou a été validé en réintroduisant volontairement la fuite correspondante : le test échoue.

## Étape 5 — Évaluation et optimisation

Évaluation sur le test (2024 → novembre 2026, 3 212 matchs jamais vus) :

| Modèle | Accuracy | F1 macro | Rappel du nul | Log loss |
|---|---|---|---|---|
| Référence naïve (toujours H) | 0,476 | 0,215 | 0 | — |
| Régression logistique par défaut | 0,608 | 0,451 | 0,01 | 0,859 |
| **Régression logistique optimisée (modèle retenu)** | 0,583 | **0,533** | **0,27** | 0,891 |
| Même modèle sans pondération (probabilités) | 0,608 | 0,451 | 0,01 | **0,859** |

![Matrice de confusion du modèle retenu](reports/figures/confusion_matrix_final.png)

- **Optimisation :** `RandomizedSearchCV` avec `TimeSeriesSplit` (5 plis), 20 configurations par algorithme,
  métrique F1 macro, choix du modèle final sur la validation croisée (pas sur le test). Les quatre algorithmes
  retiennent `class_weight="balanced"` et finissent à égalité (F1 macro 0,52-0,53) : la limite vient de
  l'information disponible, pas de l'algorithme.
- **Le nul est la classe la plus difficile** : il n'a pas de signature propre (un match équilibré peut finir de
  trois façons).
- **Pondération et probabilités :** la pondération améliore les décisions mais déforme les probabilités. On
  sauvegarde donc deux versions : `best_model.joblib` (classification) et `proba_model.joblib` (probabilités
  fidèles aux fréquences réelles, qui donnent le bon vainqueur des 6 grandes finales de la période de test).
- **Variable la plus influente :** l'écart Elo. Sans les variables Elo, le F1 macro tombe à 0,480.
- **Limites** (détaillées dans le notebook 05) : pas d'information sur les effectifs, tirs au but comptés comme
  nuls, équipes à faible historique, avantage du terrain binaire, effet d'ancienneté (`matches_played`).
- Détails : `models/metrics.json`.

---

## Bonus 1 — Automatisation et modèle réutilisable

Un seul script reproduit tout le travail : téléchargement, nettoyage, variables, recherche d'hyperparamètres,
sélection, évaluation et sauvegarde.

```powershell
python -m src.pipeline                 # complet (~4 à 7 min selon la machine)
python -m src.pipeline --n-iter 5      # recherche plus courte
python -m src.pipeline --skip-download # hors ligne, avec les CSV déjà présents
python -m src.pipeline --sqlite        # écrit aussi la base SQLite
```

Il produit `data/processed/results_clean.csv`, `models/best_model.joblib`, `models/proba_model.joblib` et
`models/metrics.json`. Vérifié : il retrouve **exactement** les hyperparamètres et les métriques du notebook 05
(graines aléatoires fixées).

Le modèle sauvegardé se réutilise sans réentraînement :

```python
from src.predict import Predictor

predictor = Predictor()  # charge models/proba_model.joblib et l'état actuel des équipes
predictor.predict_proba("France", "Brazil", neutral=True, tournament="FIFA World Cup")
# {'A': 0.391, 'D': 0.243, 'H': 0.366}
```

L'« état actuel » d'une équipe (forme, Elo après son dernier match) donne **exactement** les mêmes variables
que le calcul historique sans fuite : c'est vérifié par `tests/test_predict.py`.

## Bonus 2 — API de prédiction (FastAPI)

```powershell
uvicorn src.api:app --port 8001
```

Documentation interactive (Swagger) : http://localhost:8001/docs

| Méthode | Endpoint | Rôle |
|---|---|---|
| `POST` | `/predict` | probabilités H / D / A d'un match |
| `GET` | `/teams?q=` | liste des 337 équipes (filtre optionnel) |
| `GET` | `/teams/{team}` | état actuel d'une équipe (Elo, forme sur 5 et 10 matchs) |
| `GET` | `/tournaments` | catégories de compétition acceptées |
| `GET` | `/health` | état du service et date du dernier match connu |

```powershell
curl -X POST http://localhost:8001/predict -H "Content-Type: application/json" `
     -d '{"home_team": "France", "away_team": "Gibraltar", "tournament": "UEFA Euro qualification"}'
```

```json
{"home_team": "France", "away_team": "Gibraltar", "neutral": false, "tournament_category": "qualification",
 "probabilities": {"home_win": 0.9839, "draw": 0.0155, "away_win": 0.0006}, "prediction": "H",
 "home_elo": 2141.1, "away_elo": 1132.3, "data_until": "2026-11-17"}
```

- L'API utilise `proba_model.joblib`, la version **non pondérée** dont les probabilités sont fidèles aux
  fréquences réelles (voir étape 5).
- `tournament` accepte un nom de compétition du dataset (« FIFA World Cup ») ou une catégorie (`world_cup`).
- Erreurs gérées : équipe inconnue → `404` avec suggestions (« Frnace » → « France ») ; même équipe deux fois ou
  champ manquant → `422`. Le modèle et l'état des équipes sont chargés une seule fois au démarrage, qui
  échoue avec un message explicite si le modèle n'a pas été entraîné.

## Bonus 3 — Dashboard interactif (Streamlit)

```powershell
streamlit run app/dashboard.py --server.port 8501
```

Puis ouvrir http://localhost:8501. Trois onglets, avec un filtre de période dans la barre latérale :

- **Équipe** : bilan (matchs, victoires, nuls, défaites, buts), résultats par année, évolution du classement
  Elo, buts marqués / encaissés, résultats selon le terrain, derniers matchs et adversaires les plus fréquents ;
- **Comparer des équipes** (2 à 6) : tableau comparatif, courbes Elo, taux de victoire par décennie et, pour
  deux équipes, leurs confrontations directes ;
- **Prédire un match** : probabilités H / D / A du modèle et ce que le modèle sait des deux équipes.

Tous les graphiques sont interactifs (Plotly : survol, zoom, sélection dans la légende).

| Équipe | Comparaison | Prédiction |
|---|---|---|
| ![Onglet équipe](reports/figures/dashboard_team.png) | ![Onglet comparaison](reports/figures/dashboard_compare.png) | ![Onglet prédiction](reports/figures/dashboard_predict.png) |

Les calculs sont dans `src/dashboard_data.py` (tests unitaires) ; l'application elle-même est testée de bout en
bout sans navigateur avec `streamlit.testing` (`tests/test_dashboard_app.py`).

## Bonus 4 — Persistance SQLite et déploiement Docker

### SQLite

```powershell
python -m src.database                                   # crée data/football.db depuis le CSV nettoyé
python -m src.database top_teams_by_wins                 # exécute une requête nommée
python -m src.database team_results_by_year --param team=France
python -m src.database head_to_head --param team_a=France --param team_b=Germany
```

La base contient la table `matches` (données nettoyées, index sur la date, les équipes et la compétition) et
la vue `team_matches` (une ligne par match et par équipe), qui ramène les statistiques par équipe à de simples
agrégats SQL. Les requêtes sont dans [`sql/queries.sql`](sql/queries.sql) : équipes les plus victorieuses,
buts par décennie, résultats selon le terrain, compétitions les plus prolifiques, plus larges victoires, bilan
annuel d'une équipe, confrontations directes. Elles retrouvent exactement les chiffres calculés avec Pandas à
l'étape 3 (ex. : 676 victoires pour le Brésil ; 50,8 % / 22,8 % / 26,5 % de H / D / A à domicile).

### Docker

Prérequis : Docker Desktop (ou Docker Engine + Compose v2).

```powershell
docker compose up --build -d        # construit l'image et lance l'API et le dashboard
docker compose ps                   # les deux services doivent être « healthy »
```

| Service | URL |
|---|---|
| API (Swagger) | http://localhost:8001/docs |
| Dashboard | http://localhost:8501 |

```powershell
docker compose run --rm pipeline      # réentraîne tout (téléchargement → évaluation), écrit dans ./data et ./models
docker compose restart api dashboard  # recharge le nouveau modèle
docker compose down                   # arrête et supprime les conteneurs
```

- Une seule image (`python:3.13-slim`) sert les trois usages ; le conteneur tourne avec un utilisateur
  non-root.
- Les données nettoyées et les modèles sont versionnés : l'image démarre **sans téléchargement ni
  réentraînement**.
- Le service `pipeline` (profil `train`) n'est lancé qu'à la demande.
- Ports choisis pour ne pas entrer en conflit avec d'autres services courants (8000, 5432…).
- Vérifié sur un **clone neuf** du dépôt : construction, services « healthy », API et dashboard opérationnels ;
  le service `pipeline` a aussi été exécuté dans le conteneur.

---

## Tests

```powershell
python -m pytest          # 94 tests, environ 30 s
```

| Fichier | Ce qui est vérifié |
|---|---|
| `test_download_data.py` | téléchargement (réseau simulé), pas de fichier tronqué en cas d'erreur |
| `test_preprocessing.py` | nettoyage, types, `result` / `total_goals`, valeurs aberrantes, sauvegarde |
| `test_analysis.py` | statistiques par équipe, par terrain, par compétition, par année |
| `test_features.py` | **absence de fuite**, forme glissante, Elo, découpage chronologique |
| `test_models.py` | pipelines, préprocesseur ajusté sur le train seulement, catégorie inconnue |
| `test_evaluation.py` | métriques, matrice de confusion, `TimeSeriesSplit`, espaces de recherche |
| `test_training.py` | sélection sur validation croisée, script en ligne de commande |
| `test_predict.py` | variables d'un match à venir identiques au calcul historique |
| `test_api.py` | endpoints, codes d'erreur 404 / 422 |
| `test_dashboard_data.py`, `test_dashboard_app.py` | données du dashboard, application exécutée sans navigateur |
| `test_database.py` | base SQLite, chaque requête de `sql/queries.sql` |

## Traçabilité exigences → livrables

| Exigence du sujet | Où |
|---|---|
| Charger `results.csv`, premières / dernières lignes, dimensions, types, statistiques | notebook 01 |
| Équipes, compétitions, périodes ; matchs par année et par compétition | notebook 01 |
| Valeurs manquantes, doublons, types, valeurs aberrantes | notebook 02, `src/preprocessing.py` |
| Colonnes `result` et `total_goals` | `src/preprocessing.py::add_targets` |
| Équipes les plus victorieuses, buts par match, domicile vs neutre, compétitions, évolution | notebook 03, `src/analysis.py` |
| Graphiques : matchs par année, H/D/A, meilleurs buteurs (équipes), matrice de corrélation | notebook 03, `reports/figures/` |
| Interprétation des tendances | notebook 03 (synthèse) |
| Victoires / nuls / défaites sur les derniers matchs, buts marqués / encaissés | `src/features.py::team_form` |
| Avantage du terrain et compétition | `neutral`, `tournament_category` |
| Encodage, découpage train / test | `src/models.py::make_preprocessor`, `src/features.py::chronological_split` |
| Au moins deux algorithmes parmi LR, DT, RF, GB | les quatre (`src/models.py`) |
| Accuracy, Precision, Recall, F1, matrice de confusion, comparaison | notebook 05, `src/evaluation.py` |
| Classes difficiles, recherche d'hyperparamètres, avant / après | notebook 05 |
| Variables influentes, limites, exemples de prédictions | notebook 05 (section 5.4) |
| Données séparées chronologiquement, historique sans fuite, pas de score final | [garanties anti-fuite](#garanties-anti-fuite-testées) |
| Bonus : dashboard, API, persistance, déploiement, automatisation | sections Bonus 1 à 4 |

---

## Écarts assumés par rapport au sujet

- **Ajout d'un classement Elo** comme variable, en plus des variables listées dans le sujet : un bilan brut
  ignore le niveau des adversaires (voir étape 3). L'Elo est calculé match après match, sans fuite ; son apport
  est mesuré (F1 macro 0,533 avec, 0,480 sans).
- **Gradient boosting optimisé avec `HistGradientBoostingClassifier`** (même algorithme, variables
  discrétisées) au lieu de `GradientBoostingClassifier` : 10 à 50 fois plus rapide, ce qui rend la recherche
  d'hyperparamètres réaliste. La comparaison avant / après est faite à implémentation égale.
- **Étapes 4 et 5 dans deux notebooks** (`04_machine_learning`, `05_evaluation`) au lieu d'un seul
  `04_machine_learning` comme dans la structure indicative : un notebook et un commit par étape du sujet.
- **Téléchargement depuis le miroir GitHub officiel de l'auteur** plutôt que depuis Kaggle (mêmes fichiers,
  sans compte) : le projet est reproductible par un script.
- **Deux versions du modèle final** (pondérée pour classer, non pondérée pour les probabilités de l'API), au
  lieu d'un modèle unique : voir étape 5.
- `requirements.txt` liste les dépendances directes avec leur version exacte plutôt qu'un `pip freeze`
  complet : le fichier reste lisible et l'installation reproductible.
