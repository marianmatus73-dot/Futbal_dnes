from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from core.config import Settings


def _result(value: object) -> str:
    normalized = str(value or "").strip().upper()
    return {
        "V": "WON",
        "P": "LOST",
        "WIN": "WON",
        "LOSS": "LOST",
    }.get(normalized, normalized if normalized in {"WON", "LOST", "VOID", "UNRESOLVED"} else "OPEN")


def _parse_datetime(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def export_mobile_tip_history(
    settings: Settings,
    *,
    export_dir: Path,
    limit_per_sport: int = 5,
    now: datetime | None = None,
) -> Path:
    """Export recent real analyses for the mobile sport screens."""
    export_dir.mkdir(parents=True, exist_ok=True)
    destination = export_dir / "mobile_tip_history.json"
    sports: dict[str, list[dict]] = {}
    results_sports: dict[str, list[dict]] = {}
    generated_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    open_event_cutoff = generated_at - timedelta(hours=12)
    local_timezone = ZoneInfo("Europe/Bratislava")
    local_today = generated_at.astimezone(local_timezone).date()
    db_file = Path(settings.db_file)

    if db_file.exists():
        with sqlite3.connect(db_file) as conn:
            conn.row_factory = sqlite3.Row
            table_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sport_bets'"
            ).fetchone()
            if table_exists:
                columns = {
                    str(row[1]) for row in conn.execute("PRAGMA table_info(sport_bets)")
                }

                def field(name: str, fallback: str = "NULL") -> str:
                    return name if name in columns else f"{fallback} AS {name}"

                rows = conn.execute(
                    f"""
                    SELECT id, sport, league, event, selection, odds,
                           {field('market', "'h2h'")},
                           {field('result', "'OPEN'")},
                           {field('bookmaker')}, {field('prob_final')},
                           {field('edge')}, {field('stake')},
                           {field('closing_odds')}, {field('clv_pct')},
                           {field('settlement_source')},
                           {field('start_time')}, {field('created_at')},
                           {field('settled_at')}, {field('final_score')},
                           {field('home_goals')}, {field('away_goals')},
                           {field('tracking_mode', "'LIVE'")}
                    FROM sport_bets
                    WHERE TRIM(COALESCE(sport, '')) <> ''
                      AND TRIM(COALESCE(event, '')) <> ''
                    ORDER BY COALESCE(start_time, created_at, '') DESC, id DESC
                    """
                ).fetchall()

                # sport_bets stores every evaluated selection before the
                # professional filter.  A two-way market can therefore contain
                # both teams from the same match.  The mobile screen must show
                # one model choice per event + market, not two apparent tips
                # against each other.
                grouped: dict[str, dict[tuple[str, str], sqlite3.Row]] = {}
                results_grouped: dict[str, dict[tuple[str, str], sqlite3.Row]] = {}
                for row in rows:
                    starts_at = _parse_datetime(row["start_time"])
                    if starts_at is None:
                        continue
                    event_date = starts_at.astimezone(local_timezone).date()
                    normalized_result = _result(row["result"])
                    include_today = event_date == local_today
                    include_result = (
                        normalized_result in {"WON", "LOST", "VOID"}
                        and local_today - timedelta(days=6) <= event_date <= local_today
                    )
                    if not include_today and not include_result:
                        continue
                    # An event that already started cannot remain a future
                    # "waiting" card forever. Settlement may still recover it
                    # later, but stale OPEN rows do not belong in the mobile
                    # list of recent actionable analyses.
                    if normalized_result == "OPEN":
                        if starts_at < open_event_cutoff:
                            include_today = False
                    sport = str(row["sport"]).strip().lower()
                    key = (
                        str(row["event"]).strip().casefold(),
                        str(row["market"] or "h2h").strip().casefold(),
                    )
                    rank = (
                        float(row["edge"] or 0),
                        float(row["prob_final"] or 0),
                        float(row["stake"] or 0),
                        int(row["id"] or 0),
                    )
                    for target, include in ((grouped, include_today), (results_grouped, include_result)):
                        if not include:
                            continue
                        current = target.setdefault(sport, {}).get(key)
                        current_rank = (
                            float(current["edge"] or 0),
                            float(current["prob_final"] or 0),
                            float(current["stake"] or 0),
                            int(current["id"] or 0),
                        ) if current is not None else None
                        if current_rank is None or rank > current_rank:
                            target[sport][key] = row

                def append_grouped(source: dict[str, dict[tuple[str, str], sqlite3.Row]], destination_sports: dict[str, list[dict]]) -> None:
                    for sport, event_rows in source.items():
                        selected_rows = sorted(
                            event_rows.values(),
                            key=lambda row: (
                                str(row["start_time"] or row["created_at"] or ""),
                                int(row["id"] or 0),
                            ),
                            reverse=True,
                        )[:limit_per_sport]
                        items = destination_sports.setdefault(sport, [])
                        for row in selected_rows:
                            final_score = str(row["final_score"] or "").strip()
                            if not final_score and row["home_goals"] is not None and row["away_goals"] is not None:
                                final_score = f'{row["home_goals"]}-{row["away_goals"]}'
                            items.append(
                                {
                                    "sport": sport,
                                    "league": str(row["league"] or ""),
                                    "match": str(row["event"]),
                                    "pick": str(row["selection"] or ""),
                                    "market": str(row["market"] or "h2h"),
                                    "odds": float(row["odds"] or 0),
                                    "bookmaker": str(row["bookmaker"] or ""),
                                    "model_probability": float(row["prob_final"] or 0),
                                    "edge": float(row["edge"] or 0),
                                    "stake": float(row["stake"] or 0),
                                    "closing_odds": float(row["closing_odds"]) if row["closing_odds"] not in (None, "") else None,
                                    "clv_pct": float(row["clv_pct"]) if row["clv_pct"] not in (None, "") else None,
                                    "settlement_source": str(row["settlement_source"] or ""),
                                    "result": _result(row["result"]),
                                    "final_score": final_score or None,
                                    "start_time": row["start_time"],
                                    "created_at": row["created_at"],
                                    "settled_at": row["settled_at"],
                                    "tracking_mode": str(row["tracking_mode"] or "LIVE"),
                                    "observation_only": str(row["tracking_mode"] or "LIVE") != "LIVE",
                                }
                            )

                append_grouped(grouped, sports)
                append_grouped(results_grouped, results_sports)

            # Shadow sports deliberately learn in a separate table until their
            # sample and calibration gates are satisfied, so they do not have
            # rows in sport_bets yet. Export them as zero-stake observations so
            # the mobile app can show analysed fixtures and verified results.
            shadow_table_exists = conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='sport_shadow_candidates'"
            ).fetchone()
            if shadow_table_exists:
                shadow_rows = conn.execute(
                    """
                    SELECT id, sport, league, event, selection, market, odds,
                           bookmaker, probability, result, final_score,
                           start_time, created_at, settled_at
                    FROM sport_shadow_candidates
                    WHERE LOWER(TRIM(COALESCE(sport, ''))) IN ('handball', 'hockey')
                      AND TRIM(COALESCE(event, '')) <> ''
                    ORDER BY COALESCE(start_time, created_at, '') DESC, id DESC
                    """
                ).fetchall()

                current_shadow: dict[str, list[dict]] = {}
                result_shadow: dict[str, list[dict]] = {}
                for row in shadow_rows:
                    starts_at = _parse_datetime(row["start_time"])
                    if starts_at is None:
                        continue
                    event_date = starts_at.astimezone(local_timezone).date()
                    normalized_result = _result(row["result"])
                    include_today = event_date == local_today
                    if normalized_result == "OPEN" and starts_at < open_event_cutoff:
                        include_today = False
                    include_result = (
                        normalized_result in {"WON", "LOST", "VOID"}
                        and local_today - timedelta(days=6) <= event_date <= local_today
                    )
                    if not include_today and not include_result:
                        continue

                    probability = float(row["probability"] or 0)
                    odds = float(row["odds"] or 0)
                    item = {
                        "sport": str(row["sport"] or "").strip().lower(),
                        "league": str(row["league"] or ""),
                        "match": str(row["event"] or ""),
                        "pick": str(row["selection"] or ""),
                        "market": str(row["market"] or "h2h"),
                        "odds": odds,
                        "bookmaker": str(row["bookmaker"] or ""),
                        "model_probability": probability,
                        "edge": probability * odds - 1.0,
                        "stake": 0.0,
                        "closing_odds": None,
                        "clv_pct": None,
                        "settlement_source": "shadow_scores" if include_result else "",
                        "result": normalized_result,
                        "final_score": str(row["final_score"] or "").strip() or None,
                        "start_time": row["start_time"],
                        "created_at": row["created_at"],
                        "settled_at": row["settled_at"],
                        "tracking_mode": "SHADOW",
                        "observation_only": True,
                    }
                    if include_today:
                        current_shadow.setdefault(item["sport"], []).append(item)
                    if include_result:
                        result_shadow.setdefault(item["sport"], []).append(item)

                # Shadow sports are observation-only; expose a wider sample
                # without turning any row into an official tip or bankroll event.
                shadow_limit = max(
                    limit_per_sport,
                    int(os.getenv("SHADOW_DISPLAY_LIMIT", "20")),
                )
                for sport, items in current_shadow.items():
                    sports[sport] = items[:shadow_limit]
                for sport, items in result_shadow.items():
                    results_sports[sport] = items[:shadow_limit]

    payload = {
        "schema_version": 1,
        "generated_at": generated_at.isoformat(),
        "limit_per_sport": limit_per_sport,
        "sports": sports,
        "results_sports": results_sports,
    }
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=export_dir, suffix=".tmp", delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination

