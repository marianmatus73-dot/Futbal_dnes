from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from core.config import Settings
from core.sport_settlement import fetch_scores


@dataclass(frozen=True)
class ObservationSettlementSummary:
    score_events: int = 0
    matched_events: int = 0
    settled_rows: int = 0
    won: int = 0
    lost: int = 0
    void: int = 0
    candidate_rows: int = 0


def norm(value: str) -> str:
    """Keep result settlement independent from optional HTTP dependencies."""
    return " ".join(str(value).lower().strip().split())


def _db_path(settings: Settings) -> Path:
    return Path(settings.db_file or os.getenv("DB_FILE", "bets.db"))


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strict_score(event: dict[str, Any]) -> tuple[int, int] | None:
    """Return the score only when both named teams are explicitly present."""
    home = norm(str(event.get("home_team", "")))
    away = norm(str(event.get("away_team", "")))
    if not home or not away:
        return None

    values: dict[str, int] = {}
    for item in event.get("scores") or []:
        try:
            values[norm(str(item.get("name", "")))] = int(float(item.get("score")))
        except (TypeError, ValueError):
            return None
    if home not in values or away not in values:
        return None
    return values[home], values[away]


def _h2h_result(
    selection: str,
    home: str,
    away: str,
    home_score: int,
    away_score: int,
) -> str | None:
    choice = norm(selection)
    if choice in {"draw", "x", "remiza"}:
        return "WON" if home_score == away_score else "LOST"
    if choice == norm(home):
        return "WON" if home_score > away_score else "LOST"
    if choice == norm(away):
        return "WON" if away_score > home_score else "LOST"
    return None


def _totals_result(
    market: str,
    selection: str,
    home_score: int,
    away_score: int,
) -> str | None:
    """Settle a shadow Over/Under line encoded as ``totals_<point>``."""
    if not str(market).startswith("totals_"):
        return None
    try:
        point = float(str(market).split("_", 1)[1])
    except (TypeError, ValueError):
        return None
    total = home_score + away_score
    choice = norm(selection)
    if "over" in choice:
        return "WON" if total > point else "LOST" if total < point else "VOID"
    if "under" in choice:
        return "WON" if total < point else "LOST" if total > point else "VOID"
    return None


def open_external_event_ids(settings: Settings, sport: str) -> set[str]:
    database = _db_path(settings)
    if not database.exists():
        return set()
    with closing(sqlite3.connect(database)) as conn:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='sport_learning_observations'"
        ).fetchone()
        if not table:
            return set()
        result = {
            str(row[0])
            for row in conn.execute(
                """
                SELECT DISTINCT external_event_id
                FROM sport_learning_observations
                WHERE sport=? AND result='OPEN'
                  AND TRIM(COALESCE(external_event_id, '')) <> ''
                """,
                (sport,),
            )
        }
        candidate_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='sport_shadow_candidates'"
        ).fetchone()
        if candidate_table:
            result.update(
                str(row[0])
                for row in conn.execute(
                    """
                    SELECT DISTINCT external_event_id
                    FROM sport_shadow_candidates
                    WHERE sport=? AND result='OPEN'
                    """,
                    (sport,),
                )
            )
        return result


def open_external_event_dates(
    settings: Settings,
    sport: str,
    *,
    id_prefix: str = "",
) -> set[date]:
    """Return start dates for open events, optionally scoped to one provider."""
    database = _db_path(settings)
    if not database.exists():
        return set()
    with closing(sqlite3.connect(database)) as conn:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='sport_learning_observations'"
        ).fetchone()
        if not table:
            return set()
        rows = conn.execute(
            """
            SELECT DISTINCT start_time
            FROM sport_learning_observations
            WHERE sport=? AND result='OPEN'
              AND external_event_id LIKE ?
              AND TRIM(COALESCE(start_time, '')) <> ''
            """,
            (sport, f"{id_prefix}%"),
        ).fetchall()
    result: set[date] = set()
    for (value,) in rows:
        try:
            result.add(datetime.fromisoformat(str(value).replace("Z", "+00:00")).date())
        except ValueError:
            continue
    return result


def settle_completed_events(
    settings: Settings,
    *,
    sport: str,
    events: list[dict[str, Any]],
) -> ObservationSettlementSummary:
    """Settle already-normalized provider events by immutable external ID."""
    database = _db_path(settings)
    if not database.exists():
        return ObservationSettlementSummary()
    completed = {
        str(event.get("id", "")).strip(): event
        for event in events
        if str(event.get("id", "")).strip() and event.get("completed") is True
    }
    settled_rows = won = lost = void = matched_events = candidate_rows = 0
    settled_at = _now_utc()
    with closing(sqlite3.connect(database)) as conn:
        for event_id, event in completed.items():
            score = _strict_score(event)
            if score is None:
                continue
            home_score, away_score = score
            home = str(event.get("home_team", ""))
            away = str(event.get("away_team", ""))
            rows = conn.execute(
                "SELECT id, market, selection FROM sport_learning_observations "
                "WHERE sport=? AND external_event_id=? AND result='OPEN'",
                (sport, event_id),
            ).fetchall()
            event_updates = 0
            for row_id, market, selection in rows:
                result = (
                    _h2h_result(str(selection), home, away, home_score, away_score)
                    if str(market) == "h2h"
                    else _totals_result(str(market), str(selection), home_score, away_score)
                )
                if result is None:
                    continue
                conn.execute(
                    "UPDATE sport_learning_observations SET result=?, final_score=?, "
                    "settled_at=? WHERE id=? AND result='OPEN'",
                    (result, f"{home_score}-{away_score}", settled_at, row_id),
                )
                event_updates += 1
                settled_rows += 1
                won += result == "WON"
                lost += result == "LOST"
                void += result == "VOID"
            matched_events += event_updates > 0
            candidate_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='sport_shadow_candidates'"
            ).fetchone()
            if candidate_table:
                candidates = conn.execute(
                    "SELECT id, market, selection, odds FROM sport_shadow_candidates "
                    "WHERE sport=? AND external_event_id=? AND result='OPEN'",
                    (sport, event_id),
                ).fetchall()
                for candidate_id, market, selection, odds in candidates:
                    result = (
                        _h2h_result(str(selection), home, away, home_score, away_score)
                        if str(market) == "h2h"
                        else _totals_result(str(market), str(selection), home_score, away_score)
                    )
                    if result is None:
                        continue
                    profit = float(odds) - 1.0 if result == "WON" else -1.0
                    conn.execute(
                        "UPDATE sport_shadow_candidates SET result=?, profit_units=?, "
                        "final_score=?, settled_at=? WHERE id=? AND result='OPEN'",
                        (result, round(profit, 4), f"{home_score}-{away_score}",
                         settled_at, candidate_id),
                    )
                    candidate_rows += 1
        conn.commit()
    return ObservationSettlementSummary(
        score_events=len(completed), matched_events=matched_events,
        settled_rows=settled_rows, won=won, lost=lost, void=void,
        candidate_rows=candidate_rows,
    )


async def settle_learning_observations(
    settings: Settings,
    *,
    sport: str,
    sport_keys: list[str],
) -> ObservationSettlementSummary:
    """Settle shadow observations using the provider's immutable event ID.

    Team-name similarity is intentionally not a fallback. An unmatched row is
    safer left OPEN than assigned a result from a different event.
    """
    api_key = settings.odds_api_key or os.getenv("ODDS_API_KEY", "")
    if not api_key:
        return ObservationSettlementSummary()
    open_ids = open_external_event_ids(settings, sport)
    if not open_ids:
        return ObservationSettlementSummary()

    completed: dict[str, dict[str, Any]] = {}
    for sport_key in dict.fromkeys(key.strip() for key in sport_keys if key.strip()):
        for event in await fetch_scores(api_key, sport_key, days_from=3):
            event_id = str(event.get("id", "")).strip()
            if event_id in open_ids and event.get("completed") is True:
                completed[event_id] = event

    return settle_completed_events(settings, sport=sport, events=list(completed.values()))

