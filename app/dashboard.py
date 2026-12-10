"""Dashboard Streamlit — yousFootML.

Lancement : streamlit run app/dashboard.py --server.port 8501
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_data as dd
from src import features as ft
from src.predict import Predictor
from src.preprocessing import CLEAN_RESULTS_PATH, load_clean_results

st.set_page_config(page_title="yousFootML", page_icon="⚽", layout="wide")

OUTCOME_COLORS = {"W": "#2a9d8f", "D": "#e9c46a", "L": "#e76f51"}
OUTCOME_LABELS = {"W": "Victoires", "D": "Nuls", "L": "Défaites"}
VENUE_LABELS = {"home": "Domicile", "away": "Extérieur", "neutral": "Terrain neutre"}
CATEGORY_LABELS = {"friendly": "Match amical", "qualification": "Qualifications", "nations_league": "Ligue des nations",
                   "continental": "Phase finale continentale", "world_cup": "Coupe du monde", "other": "Autre tournoi"}


# --- data (cached) ------------------------------------------------------------------------------

@st.cache_data(show_spinner="Chargement des matchs…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    matches = load_clean_results()
    return matches, dd.team_long_with_elo(matches), ft.compute_elo(matches).ratings


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_predictor() -> Predictor:
    return Predictor()


if not CLEAN_RESULTS_PATH.exists():
    st.error("Données nettoyées introuvables. Lancez d'abord `python -m src.pipeline`.")
    st.stop()

matches, long, current_elo = load_data()
teams = sorted(long["team"].unique())
min_year, max_year = int(long["year"].min()), int(long["year"].max())
team_match_counts = long["team"].value_counts()


def team_index(name: str) -> int:
    return teams.index(name) if name in teams else 0


# --- sidebar ------------------------------------------------------------------------------------

st.sidebar.title("⚽ yousFootML")
st.sidebar.caption(
    f"{len(matches):,} matchs internationaux, {matches['date'].min():%Y} → {matches['date'].max():%d/%m/%Y}".replace(",", " ")
)
years = st.sidebar.slider("Période analysée", min_year, max_year, (1990, max_year))
st.sidebar.markdown(
    "Source : *International Football Results* (Mart Jürisoo, Kaggle, CC0).  \n"
    "Elo : classement calculé match après match (courbes : note **avant** chaque match ; "
    "« Elo actuel » : note après le dernier match)."
)

tab_team, tab_compare, tab_predict = st.tabs(["📊 Équipe", "⚖️ Comparer des équipes", "🔮 Prédire un match"])


# --- tab 1: one team ----------------------------------------------------------------------------

with tab_team:
    team = st.selectbox("Équipe", teams, index=team_index("France"), key="team")
    rows = dd.team_matches(long, team, years)
    if rows.empty:
        st.info(f"Aucun match de {team} entre {years[0]} et {years[1]}.")
    else:
        summary = dd.team_summary(rows)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Matchs", summary["matches"])
        c2.metric("Victoires", summary["wins"], f"{summary['win_rate']:.0%} des matchs", delta_color="off")
        c3.metric("Nuls / défaites", f"{summary['draws']} / {summary['losses']}")
        c4.metric("Buts marqués / encaissés par match",
                  f"{summary['goals_for_per_match']:.2f} / {summary['goals_against_per_match']:.2f}")
        c5.metric("Elo actuel", f"{current_elo[team]:.0f}")

        left, right = st.columns(2)
        yearly = dd.yearly_results(rows).reset_index()
        fig = px.bar(yearly.melt(id_vars="year", value_vars=dd.OUTCOMES, var_name="issue", value_name="matchs"),
                     x="year", y="matchs", color="issue", color_discrete_map=OUTCOME_COLORS,
                     labels={"year": "Année", "issue": "Issue"}, title="Résultats par année")
        fig.for_each_trace(lambda t: t.update(name=OUTCOME_LABELS[t.name]))
        left.plotly_chart(fig, width="stretch")

        fig = px.line(rows, x="date", y="elo", title="Évolution du classement Elo",
                      hover_data={"opponent": True, "goals_for": True, "goals_against": True, "tournament": True},
                      labels={"date": "Date", "elo": "Elo", "opponent": "Adversaire", "goals_for": "Buts pour",
                              "goals_against": "Buts contre", "tournament": "Compétition"})
        right.plotly_chart(fig, width="stretch")

        left, right = st.columns(2)
        fig = go.Figure([
            go.Scatter(x=yearly["year"], y=yearly["goals_for"], name="Marqués", mode="lines+markers"),
            go.Scatter(x=yearly["year"], y=yearly["goals_against"], name="Encaissés", mode="lines+markers"),
        ]).update_layout(title="Buts marqués et encaissés par année", xaxis_title="Année", yaxis_title="Buts")
        left.plotly_chart(fig, width="stretch")

        venue = dd.results_by_venue(rows).rename(index=VENUE_LABELS)
        fig = px.bar(venue[dd.OUTCOMES].div(venue["matches"], axis=0).reset_index()
                     .melt(id_vars="venue", var_name="issue", value_name="part"),
                     x="part", y="venue", color="issue", orientation="h", color_discrete_map=OUTCOME_COLORS,
                     title="Résultats selon le terrain", labels={"venue": "", "part": "Part des matchs", "issue": "Issue"})
        fig.for_each_trace(lambda t: t.update(name=OUTCOME_LABELS[t.name]))
        fig.update_xaxes(tickformat=".0%")
        right.plotly_chart(fig, width="stretch")

        left, right = st.columns([3, 2])
        left.subheader("Derniers matchs")
        last = rows.sort_values("date", ascending=False).head(10)
        left.dataframe(
            last.assign(date=last["date"].dt.date, score=last["goals_for"].astype(str) + "-" + last["goals_against"].astype(str),
                        lieu=last["venue"].map(VENUE_LABELS))[["date", "opponent", "score", "outcome", "lieu", "tournament"]]
            .rename(columns={"date": "Date", "opponent": "Adversaire", "score": "Score", "outcome": "Issue",
                             "tournament": "Compétition", "lieu": "Lieu"}),
            hide_index=True, width="stretch")
        right.subheader("Adversaires les plus fréquents")
        opponents = rows.groupby("opponent")["outcome"].value_counts().unstack(fill_value=0).reindex(
            columns=dd.OUTCOMES, fill_value=0)
        opponents["matchs"] = opponents.sum(axis=1)
        right.dataframe(opponents.sort_values("matchs", ascending=False).head(10)
                        .rename(columns={**OUTCOME_LABELS, "matchs": "Matchs"}).rename_axis("Adversaire"),
                        width="stretch")


# --- tab 2: compare teams -----------------------------------------------------------------------

with tab_compare:
    selection = st.multiselect("Équipes à comparer (2 à 6)", teams,
                               default=[t for t in ["France", "Brazil", "Spain", "Argentina"] if t in teams],
                               max_selections=6)
    if len(selection) < 2:
        st.info("Choisissez au moins deux équipes.")
    else:
        table = pd.DataFrame({t: dd.team_summary(dd.team_matches(long, t, years)) for t in selection}).T
        table["elo actuel"] = [current_elo[t] for t in selection]
        st.dataframe(
            table.rename(columns={"matches": "Matchs", "wins": "Victoires", "draws": "Nuls", "losses": "Défaites",
                                  "win_rate": "% victoires", "goals_for_per_match": "Buts pour / match",
                                  "goals_against_per_match": "Buts contre / match", "elo actuel": "Elo"})
            .style.format({"% victoires": "{:.1%}", "Buts pour / match": "{:.2f}", "Buts contre / match": "{:.2f}",
                           "Elo": "{:.0f}", "Matchs": "{:.0f}", "Victoires": "{:.0f}", "Nuls": "{:.0f}",
                           "Défaites": "{:.0f}"}),
            width="stretch")

        subset = long[long["team"].isin(selection) & long["year"].between(*years)]
        left, right = st.columns(2)
        fig = px.line(subset, x="date", y="elo", color="team", title="Classement Elo",
                      labels={"date": "Date", "elo": "Elo", "team": "Équipe"})
        left.plotly_chart(fig, width="stretch")

        decade = subset.assign(decennie=subset["year"] // 10 * 10).groupby(["decennie", "team"])["outcome"].apply(
            lambda s: (s == "W").mean()).reset_index(name="win_rate")
        fig = px.bar(decade, x="decennie", y="win_rate", color="team", barmode="group",
                     title="Taux de victoire par décennie", labels={"decennie": "Décennie", "win_rate": "% victoires",
                                                                   "team": "Équipe"})
        fig.update_yaxes(tickformat=".0%")
        right.plotly_chart(fig, width="stretch")

        if len(selection) == 2:
            a, b = selection
            h2h = dd.head_to_head(matches[matches["year"].between(*years)], a, b)
            st.subheader(f"Confrontations directes : {a} – {b}")
            if h2h.empty:
                st.info("Aucune confrontation sur la période.")
            else:
                score = dd.head_to_head_summary(h2h, a, b)
                c1, c2, c3 = st.columns(3)
                c1.metric(f"Victoires {a}", score[a])
                c2.metric("Nuls", score["draws"])
                c3.metric(f"Victoires {b}", score[b])
                st.dataframe(h2h.sort_values("date", ascending=False)
                             .assign(date=h2h["date"].dt.date)[["date", "home_team", "home_score", "away_score",
                                                                "away_team", "tournament"]]
                             .rename(columns={"date": "Date", "home_team": "Domicile", "home_score": "",
                                              "away_score": " ", "away_team": "Extérieur", "tournament": "Compétition"}),
                             hide_index=True, width="stretch")


# --- tab 3: prediction --------------------------------------------------------------------------

with tab_predict:
    try:
        predictor = load_predictor()
    except FileNotFoundError as error:
        st.error(f"{error}")
        st.stop()

    st.caption("Probabilités estimées par le modèle de l'étape 5 (régression logistique, version non pondérée), "
               f"à partir de l'état des équipes après le {predictor.last_match_date:%d/%m/%Y}.")
    active = [t for t in predictor.teams if team_match_counts.get(t, 0) >= 30]
    c1, c2, c3, c4 = st.columns([3, 3, 2, 3])
    home = c1.selectbox("Équipe à domicile (citée en premier)", active, index=active.index("France") if "France" in active else 0)
    away = c2.selectbox("Équipe à l'extérieur", active, index=active.index("Brazil") if "Brazil" in active else 1)
    neutral = c3.toggle("Terrain neutre", value=True)
    category = c4.selectbox("Compétition", ft.TOURNAMENT_CATEGORIES, index=ft.TOURNAMENT_CATEGORIES.index("world_cup"),
                            format_func=CATEGORY_LABELS.get)
    st.caption("Seules les équipes ayant joué au moins 30 matchs sont proposées (historique suffisant).")

    if home == away:
        st.warning("Choisissez deux équipes différentes.")
    else:
        proba = predictor.predict_proba(home, away, neutral=neutral, tournament=category)
        labels = {"H": f"Victoire {home}", "D": "Match nul", "A": f"Victoire {away}"}
        c1, c2, c3 = st.columns(3)
        for column, key in zip((c1, c2, c3), ("H", "D", "A")):
            column.metric(labels[key], f"{proba[key]:.0%}")
        fig = go.Figure(go.Bar(x=[proba[k] for k in "HDA"], y=[labels[k] for k in "HDA"], orientation="h",
                               marker_color=["#2a9d8f", "#e9c46a", "#e76f51"],
                               text=[f"{proba[k]:.1%}" for k in "HDA"], textposition="auto"))
        fig.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed"),
                          height=250, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")

        state_home, state_away = predictor.team_state(home), predictor.team_state(away)
        indicators = {
            "Elo": ("elo", "{:.0f}"),
            "Victoires (10 derniers matchs)": ("wins_last10", "{:.0f}"),
            "Nuls (10 derniers matchs)": ("draws_last10", "{:.0f}"),
            "Défaites (10 derniers matchs)": ("losses_last10", "{:.0f}"),
            "Buts marqués / match (10 derniers)": ("goals_for_avg_last10", "{:.2f}"),
            "Buts encaissés / match (10 derniers)": ("goals_against_avg_last10", "{:.2f}"),
            "Matchs internationaux joués": ("matches_played", "{:.0f}"),
        }
        st.subheader("Ce que le modèle sait des deux équipes")
        st.dataframe(pd.DataFrame({home: [fmt.format(state_home[k]) for k, fmt in indicators.values()],
                                   away: [fmt.format(state_away[k]) for k, fmt in indicators.values()]},
                                  index=list(indicators)), width="stretch")
        st.caption("Le modèle ne connaît ni les compositions d'équipe, ni les blessures : environ 6 prédictions sur 10 "
                   "sont correctes sur 2024-2026, et le match nul reste l'issue la plus difficile à anticiper.")
