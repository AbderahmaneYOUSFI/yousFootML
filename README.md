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
- **Étapes 4 et 5 dans deux notebooks** (`04_machine_learning`, `05_evaluation`) au lieu d'un seul
  `04_machine_learning` comme dans la structure indicative : un notebook et un commit par étape du sujet.

- `requirements.txt` liste les dépendances directes avec leur version exacte plutôt qu'un `pip freeze`
  complet : le fichier reste lisible et l'installation reproductible.
