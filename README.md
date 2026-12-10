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

## Écarts assumés par rapport au sujet

- `requirements.txt` liste les dépendances directes avec leur version exacte plutôt qu'un `pip freeze`
  complet : le fichier reste lisible et l'installation reproductible.
