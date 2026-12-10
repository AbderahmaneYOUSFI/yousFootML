-- Requêtes SQL utiles sur la base SQLite des matchs nettoyés (table `matches`).
-- Chaque requête est précédée d'une ligne « -- name: <nom> » : `src.database.run_named_query` les exécute
-- par leur nom. Les paramètres nommés (:team, :team_a…) sont passés en Python.
-- En ligne de commande : sqlite3 data/football.db < sql/queries.sql (sans les requêtes paramétrées).

-- name: top_teams_by_wins
-- Équipes ayant remporté le plus de matchs (à domicile et à l'extérieur).
SELECT team, COUNT(*) AS matches,
       SUM(outcome = 'W') AS wins,
       ROUND(1.0 * SUM(outcome = 'W') / COUNT(*), 3) AS win_rate
FROM team_matches
GROUP BY team
ORDER BY wins DESC
LIMIT 10;

-- name: goals_by_decade
-- Nombre de matchs et moyenne de buts par match, par décennie.
SELECT (year / 10) * 10 AS decade, COUNT(*) AS matches, ROUND(AVG(total_goals), 2) AS avg_goals
FROM matches
GROUP BY decade
ORDER BY decade;

-- name: results_by_venue
-- Répartition H / D / A selon que le terrain est neutre ou non.
SELECT CASE neutral WHEN 1 THEN 'neutral' ELSE 'home' END AS venue,
       COUNT(*) AS matches,
       ROUND(AVG(result = 'H'), 3) AS home_win_share,
       ROUND(AVG(result = 'D'), 3) AS draw_share,
       ROUND(AVG(result = 'A'), 3) AS away_win_share
FROM matches
GROUP BY venue;

-- name: top_scoring_tournaments
-- Compétitions avec le plus de buts par match (au moins 100 matchs).
SELECT tournament, COUNT(*) AS matches, ROUND(AVG(total_goals), 2) AS avg_goals
FROM matches
GROUP BY tournament
HAVING COUNT(*) >= 100
ORDER BY avg_goals DESC
LIMIT 10;

-- name: biggest_wins
-- Plus larges victoires de l'histoire.
SELECT date, home_team, away_team, home_score, away_score, tournament
FROM matches
ORDER BY ABS(goal_diff) DESC, total_goals DESC
LIMIT 10;

-- name: team_results_by_year
-- Bilan annuel d'une équipe (paramètre :team).
SELECT year, COUNT(*) AS matches,
       SUM(outcome = 'W') AS wins, SUM(outcome = 'D') AS draws, SUM(outcome = 'L') AS losses,
       SUM(goals_for) AS goals_for, SUM(goals_against) AS goals_against
FROM team_matches
WHERE team = :team
GROUP BY year
ORDER BY year;

-- name: head_to_head
-- Confrontations directes entre deux équipes (paramètres :team_a et :team_b).
SELECT date, home_team, home_score, away_score, away_team, tournament
FROM matches
WHERE (home_team = :team_a AND away_team = :team_b)
   OR (home_team = :team_b AND away_team = :team_a)
ORDER BY date DESC;
