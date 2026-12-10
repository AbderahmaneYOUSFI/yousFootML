# yousFootML — Prédire l'issue des matchs internationaux de football

Analyse des résultats des matchs internationaux (1872 → 2026) et modèle de Machine Learning qui prédit
l'issue d'un match : **H** (victoire à domicile), **D** (nul) ou **A** (victoire à l'extérieur).

> 🚧 Projet en cours de réalisation. Ce README est complété à chaque étape.

## Données

- Source du sujet : [International Football Results — Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)
  (Mart Jürisoo, licence CC0).
- Miroir officiel de l'auteur, utilisé pour un téléchargement automatique sans compte Kaggle :
  [github.com/martj42/international_results](https://github.com/martj42/international_results).

## Installation (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Linux/macOS : `source .venv/bin/activate`.

## Exécution

```powershell
python -m src.download_data      # télécharge les 4 CSV dans data/raw/ (--force pour rafraîchir)
jupyter notebook                 # puis ouvrir les notebooks dans l'ordre
python -m pytest                 # lance les tests
```

| Étape du sujet | Notebook |
|---|---|
| 1. Importation et exploration | [`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb) |
| 2. Nettoyage et préparation | [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) → `data/processed/results_clean.csv` |
| 3. Analyse statistique et visualisation | [`notebooks/03_analysis.ipynb`](notebooks/03_analysis.ipynb) → `reports/figures/` |
| 4. Feature engineering et Machine Learning | [`notebooks/04_machine_learning.ipynb`](notebooks/04_machine_learning.ipynb) |
| 5. Évaluation et optimisation | [`notebooks/05_evaluation.ipynb`](notebooks/05_evaluation.ipynb) → `models/` |

> Le notebook 05 relance la recherche d'hyperparamètres : compter environ 6 minutes d'exécution.

## Structure

```
data/raw/          CSV bruts (téléchargés, non versionnés)
data/processed/    données nettoyées
notebooks/         un notebook par étape du sujet
src/               logique réutilisable (nettoyage, features, modèles, évaluation)
models/            modèles entraînés et métriques
reports/figures/   graphiques exportés
tests/             tests pytest
```

## Principaux résultats de l'analyse (étape 3)

| | |
|---|---|
| ![Issue des matchs selon le terrain](reports/figures/results_by_venue.png) | ![Buts par match](reports/figures/goals_per_match_by_year.png) |

- **Avantage du terrain :** 51 % de victoires à domicile contre 26 % à l'extérieur ; 44 % contre 34 % sur terrain neutre.
- **Le nul est minoritaire** (22,7 %) et presque indépendant du terrain : la classe la plus difficile à prédire.
- **Buts :** plus de 4 par match avant 1960, stable autour de 2,75 depuis 1990.
- **Équipes :** le Brésil compte le plus de victoires (676) ; l'Angleterre a marqué le plus de buts (2 420).

## Modélisation (étape 4)

- **Variables (29), toutes calculées sur les matchs antérieurs uniquement :** victoires, nuls, défaites et
  moyennes de buts marqués / encaissés sur les 5 et 10 derniers matchs, nombre de matchs joués, classement Elo
  avant le match, écarts domicile − extérieur, terrain neutre, catégorie de compétition.
- **Découpage chronologique :** entraînement 2000-2023 (22 837 matchs), test 2024 → novembre 2026 (3 212 matchs).
- **Pipelines scikit-learn** (imputation, standardisation, one-hot) ajustés sur le train seulement.
- **Modèles :** régression logistique, arbre de décision, forêt aléatoire, gradient boosting, et une
  référence naïve (toujours « victoire à domicile », 47,6 % d'accuracy).

### Garanties anti-fuite (testées)

| Règle | Test |
|---|---|
| Les variables d'un match ne dépendent pas de son score ni des matchs suivants | `test_features_do_not_change_when_current_or_future_scores_change` |
| Fenêtres glissantes décalées (`shift(1)`) | `test_form_features_only_use_previous_matches` |
| Deux matchs d'une équipe le même jour ne se voient pas | `test_matches_on_the_same_day_do_not_see_each_other`, `test_elo_same_day_matches_use_ratings_from_start_of_day` |
| Aucun score final parmi les variables | `test_feature_columns_never_include_final_scores` |
| Découpage chronologique | `test_chronological_split` |
| Encodeur et scaler ajustés sur le train seulement | `test_preprocessing_is_fitted_on_training_data_only` |

Chaque garde-fou a été validé en réintroduisant volontairement la fuite correspondante : le test échoue.

## Bonus 1 — Automatisation et modèle réutilisable

Un seul script reproduit tout le travail : téléchargement, nettoyage, variables, recherche d'hyperparamètres,
sélection, évaluation et sauvegarde.

```powershell
python -m src.pipeline                 # complet (~4 à 7 min selon la machine)
python -m src.pipeline --n-iter 5      # recherche plus courte
python -m src.pipeline --skip-download # hors ligne, avec les CSV déjà présents
```

Il produit `data/processed/results_clean.csv`, `models/best_model.joblib`, `models/proba_model.joblib` et
`models/metrics.json`. Vérifié : il retrouve **exactement** les hyperparamètres et les métriques du notebook 05
(graines aléatoires fixées).

Le modèle sauvegardé se réutilise sans réentraînement :

```python
from src.predict import Predictor

predictor = Predictor()  # charge models/proba_model.joblib et l'état actuel des équipes
predictor.predict_proba("France", "Brazil", neutral=True, tournament="FIFA World Cup")
# {'A': ..., 'D': ..., 'H': ...}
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
docker compose run --rm pipeline    # réentraîne tout (téléchargement → évaluation), écrit dans ./data et ./models
docker compose restart api dashboard  # recharge le nouveau modèle
docker compose down                 # arrête et supprime les conteneurs
```

- Une seule image (`python:3.13-slim`) sert les trois usages ; le conteneur tourne avec un utilisateur
  non-root.
- Les données nettoyées et les modèles sont versionnés : l'image démarre **sans téléchargement ni
  réentraînement**.
- Le service `pipeline` (profil `train`) n'est lancé qu'à la demande.
- Ports choisis pour ne pas entrer en conflit avec d'autres services courants (8000, 5432…).

## Résultats (étape 5)

Évaluation sur le test (2024 → novembre 2026, 3 212 matchs jamais vus) :

| Modèle | Accuracy | F1 macro | Rappel du nul | Log loss |
|---|---|---|---|---|
| Référence naïve (toujours H) | 0,476 | 0,215 | 0 | — |
| Régression logistique par défaut | 0,608 | 0,451 | 0,01 | 0,859 |
| **Régression logistique optimisée (modèle retenu)** | 0,583 | **0,533** | **0,27** | 0,891 |
| Même modèle sans pondération (probabilités) | 0,608 | 0,451 | 0,01 | **0,859** |

![Matrice de confusion du modèle retenu](reports/figures/confusion_matrix_final.png)

- **Optimisation :** `RandomizedSearchCV` avec `TimeSeriesSplit` (5 plis), 20 configurations par algorithme,
  métrique F1 macro. Les quatre algorithmes retiennent `class_weight="balanced"` et finissent à égalité
  (F1 macro 0,52-0,53) : la limite vient de l'information disponible, pas de l'algorithme.
- **Le nul est la classe la plus difficile** : il n'a pas de signature propre (un match équilibré peut finir de
  trois façons).
- **Pondération et probabilités :** la pondération améliore les décisions mais déforme les probabilités. On
  sauvegarde donc deux versions : `best_model.joblib` (classification) et `proba_model.joblib` (probabilités
  fidèles aux fréquences réelles, qui donnent le bon vainqueur des 6 grandes finales de la période de test).
- **Variable la plus influente :** l'écart Elo. Sans les variables Elo, le F1 macro tombe à 0,480.
- Détails : `models/metrics.json`.

## Choix de nettoyage

- **Scores manquants** = matchs programmés non joués → supprimés (aucun dans la version du 17/11/2026).
- **Doublons** : aucun doublon exact ; le seul doublon sur (date, équipes) correspond à deux matchs réels
  joués le même jour avec des scores différents → conservé.
- **Scores aberrants** (règle de Tukey sur le total de buts) : signalés dans `score_outlier` mais **conservés**,
  car ce sont des matchs réels (ex. Australie 31-0 Samoa américaines, record homologué).
- **Noms d'équipes** : `results.csv` utilise déjà le nom actuel de chaque équipe, aucune harmonisation nécessaire.

## Écarts assumés par rapport au sujet

- **Ajout d'un classement Elo** comme variable, en plus des variables listées dans le sujet : un bilan brut
  ignore le niveau des adversaires (voir étape 3). L'Elo est calculé match après match, sans fuite.
- **Gradient boosting optimisé avec `HistGradientBoostingClassifier`** (même algorithme, variables
  discrétisées) au lieu de `GradientBoostingClassifier` : 10 à 50 fois plus rapide, ce qui rend la recherche
  d'hyperparamètres réaliste. La comparaison avant / après est faite à implémentation égale.
- **Étapes 4 et 5 dans deux notebooks** (`04_machine_learning`, `05_evaluation`) au lieu d'un seul
  `04_machine_learning` comme dans la structure indicative : un notebook et un commit par étape du sujet.

- `requirements.txt` liste les dépendances directes avec leur version exacte plutôt qu'un `pip freeze`
  complet : le fichier reste lisible et l'installation reproductible.
