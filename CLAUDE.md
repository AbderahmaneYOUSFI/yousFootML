# CLAUDE.md — yousFootML

Contexte de projet pour les assistants de code. Le README est destiné aux humains, ce fichier aux agents.

## Projet

Analyse des résultats des matchs internationaux de football (dataset *International Football Results*,
Mart Jürisoo, CC0) et prédiction de l'issue d'un match : `H` (victoire à domicile), `D` (nul), `A` (victoire
à l'extérieur). Test technique Data Science / ML.

Stack imposée : Python ≥ 3.9, Pandas, NumPy, Matplotlib/Seaborn, Scikit-learn, Jupyter, Git.

## Organisation

- `src/` : toute la logique (testable, réutilisée par les notebooks, le script, l'API et le dashboard).
  - `download_data.py` : téléchargement des CSV dans `data/raw/`.
  - `preprocessing.py` : nettoyage, colonnes `result` et `total_goals`.
  - `features.py` : statistiques historiques **sans fuite**.
  - `models.py` : pipelines scikit-learn.
  - `evaluation.py` : métriques, matrice de confusion, importances.
- `notebooks/` : un notebook par étape du sujet ; ils importent `src/` et racontent la démarche (en français).
- `tests/` : pytest. Lancer avec `.venv/Scripts/python -m pytest` (Windows).
- `data/raw/` est ignoré par git ; `data/processed/`, `models/` et `reports/figures/` sont versionnés.

## Décisions de cadrage (validées)

- Entraînement sur les matchs **depuis le 01/01/2000** ; l'historique complet (depuis 1872) sert au calcul
  de la forme des équipes.
- Découpage **chronologique** : train ≤ 31/12/2023, test = 2024 → dernier match joué.
- Bonus dans l'ordre : script d'automatisation + modèle sauvegardé → API FastAPI (port 8001)
  → dashboard Streamlit (port 8501) → Docker + SQLite.

## Règles anti-fuite (non négociables)

1. Jamais de découpage aléatoire entre train et test.
2. Les features d'un match ne dépendent que des matchs **strictement antérieurs** (`shift(1)` par équipe avant
   toute agrégation glissante). Les matchs joués le même jour ne se voient pas entre eux.
3. Jamais `home_score`, `away_score`, `total_goals` (ou dérivés du match courant) comme variables explicatives.
4. Recherche d'hyperparamètres avec `TimeSeriesSplit`, jamais `KFold` mélangé.
5. Encodeurs et scalers dans un `Pipeline`, ajustés sur le train seulement.

Chaque règle est couverte par un test dans `tests/`.

## Conventions

- Code, noms de variables et messages de commit en **anglais** ; notebooks, README et interface en **français**.
- Commits conventionnels (`feat:`, `fix:`, `docs:`, `test:`, `chore:`), **un commit par étape du sujet**,
  sans ligne `Co-Authored-By` ni mention d'IA.
- Tests d'abord pour la logique métier.
- Tout écart volontaire au sujet est documenté dans le README (« Écarts assumés par rapport au sujet »).
- Avant d'annoncer qu'une étape est finie : `pytest` vert et notebooks exécutés de bout en bout
  (`jupyter nbconvert --to notebook --execute --inplace`).
