"""REST API: H/D/A probabilities of an upcoming international match.

Run:  uvicorn src.api:app --port 8001
Docs: http://localhost:8001/docs
"""
from __future__ import annotations

import difflib
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from src import features as ft
from src.predict import Predictor, UnknownTeamError


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Model and team states are loaded once (cached) and shared by every request."""
    return Predictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # fail fast at startup if the model or the data is missing (respects test overrides)
    app.dependency_overrides.get(get_predictor, get_predictor)()
    yield


app = FastAPI(
    title="yousFootML — API de prédiction",
    description=(
        "Probabilités de victoire à domicile (H), de match nul (D) et de victoire à l'extérieur (A) "
        "d'un match international, à partir de la forme récente et du classement Elo des équipes."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class MatchRequest(BaseModel):
    home_team: str = Field(..., examples=["France"], description="Équipe citée en premier (à domicile)")
    away_team: str = Field(..., examples=["Brazil"], description="Équipe citée en second (à l'extérieur)")
    neutral: bool = Field(False, description="Match sur terrain neutre")
    tournament: str = Field(
        "Friendly", examples=["FIFA World Cup"],
        description=f"Nom de la compétition (ex. « UEFA Euro ») ou catégorie : {', '.join(ft.TOURNAMENT_CATEGORIES)}",
    )

    @model_validator(mode="after")
    def different_teams(self):
        if self.home_team.strip() == self.away_team.strip():
            raise ValueError("home_team et away_team doivent être différentes")
        return self


class Probabilities(BaseModel):
    home_win: float = Field(..., description="P(H)")
    draw: float = Field(..., description="P(D)")
    away_win: float = Field(..., description="P(A)")


class Prediction(BaseModel):
    home_team: str
    away_team: str
    neutral: bool
    tournament_category: str
    probabilities: Probabilities
    prediction: str = Field(..., description="Issue la plus probable : H, D ou A")
    home_elo: float
    away_elo: float
    data_until: str = Field(..., description="Date du dernier match pris en compte")


def _unknown_team(predictor: Predictor, error: UnknownTeamError, team: str) -> HTTPException:
    suggestions = difflib.get_close_matches(team, predictor.teams, n=3, cutoff=0.6)
    return HTTPException(status_code=404, detail={"error": str(error), "suggestions": suggestions})


@app.get("/health", tags=["service"])
def health(predictor: Predictor = Depends(get_predictor)):
    return {"status": "ok", "teams": len(predictor.teams), "data_until": str(predictor.last_match_date.date())}


@app.get("/teams", tags=["équipes"], response_model=list[str])
def list_teams(q: str | None = Query(None, description="Filtre (insensible à la casse)"),
               predictor: Predictor = Depends(get_predictor)):
    teams = predictor.teams
    return [t for t in teams if q.lower() in t.lower()] if q else teams


@app.get("/teams/{team}", tags=["équipes"])
def team_state(team: str, predictor: Predictor = Depends(get_predictor)):
    try:
        state = predictor.team_state(team)
    except UnknownTeamError as error:
        raise _unknown_team(predictor, error, team)
    return {"team": team, **{k: round(v, 3) for k, v in state.items()}}


@app.get("/tournaments", tags=["compétitions"])
def tournaments():
    return {"categories": ft.TOURNAMENT_CATEGORIES,
            "examples": {"Friendly": "friendly", "FIFA World Cup qualification": "qualification",
                         "UEFA Nations League": "nations_league", "UEFA Euro": "continental",
                         "FIFA World Cup": "world_cup", "Island Games": "other"}}


@app.post("/predict", tags=["prédiction"], response_model=Prediction)
def predict(match: MatchRequest, predictor: Predictor = Depends(get_predictor)):
    home, away = match.home_team.strip(), match.away_team.strip()
    for team in (home, away):
        if team not in predictor.states:
            raise _unknown_team(predictor, UnknownTeamError(f"Unknown team: {team!r}"), team)
    proba = predictor.predict_proba(home, away, neutral=match.neutral, tournament=match.tournament)
    category = match.tournament if match.tournament in ft.TOURNAMENT_CATEGORIES else ft.tournament_category(match.tournament)
    return Prediction(
        home_team=home,
        away_team=away,
        neutral=match.neutral,
        tournament_category=category,
        probabilities=Probabilities(home_win=round(proba["H"], 4), draw=round(proba["D"], 4),
                                    away_win=round(proba["A"], 4)),
        prediction=max(proba, key=proba.get),
        home_elo=round(predictor.states[home]["elo"], 1),
        away_elo=round(predictor.states[away]["elo"], 1),
        data_until=str(predictor.last_match_date.date()),
    )
