from __future__ import annotations

import hashlib
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import Settings
from core.market import consensus_h2h, best_outlier_prices, dedupe_best_bets, no_vig_probs
from core.odds_api import fetch_odds
from core.monte_carlo import simulate_single_bet
from core.sport_quant import (
    bookmaker_grade,
    discover_active_sport_keys,
    elo_adjustment,
    init_sport_db,
    refresh_bookmaker_stats,
    sport_analytics_report,
    update_closing_lines,
    poisson_hockey_adjustment,
)
from core.sport_settlement import settle_sport_bets
from core.staking import kelly_stake
from core.types import Bet, SportResult
from sports.base import SportModule
from core.meta_model import MetaFeatures, predict_probability
from core.adaptive_weights import (
    sport_weight,
    bookmaker_weight,
    league_weight,
)


DEFAULT_HOCKEY_SPORT_KEYS = (
    "icehockey_nhl",
    "icehockey_ahl",
    "icehockey_sweden_hockey_league",
    "icehockey_sweden_allsvenskan",
    "icehockey_liiga",
    "icehockey_mestis",
)


def select_hockey_sport_keys(
    configured_keys: list[str],
    active_keys: set[str],
) -> list[str]:
    """Keep configured leagues and add every active non-outright hockey league."""
    configured = list(dict.fromkeys(
        key.strip() for key in configured_keys if key.strip()
    ))
    if not active_keys:
        return configured

    active_hockey = {
        key for key in active_keys
        if key.startswith("icehockey_")
        and not key.endswith("_winner")
        and "championship_winner" not in key
    }
    selected = [key for key in configured if key in active_hockey]
    selected.extend(sorted(active_hockey.difference(selected)))
    return selected


def hockey_min_bookmakers(sport_key: str) -> int:
    """European/AHL markets are thinner than NHL but still need consensus."""
    if sport_key == "icehockey_nhl":
        return max(2, int(os.getenv("MIN_HOCKEY_BOOKMAKERS", "3")))
    return max(2, int(os.getenv("HOCKEY_SECONDARY_MIN_BOOKMAKERS", "2")))



def _mc_probability(result: Any) -> float:
    """Read Monte Carlo probability across older/newer result objects."""
    value = getattr(result, "win_probability", None)
    if value is None:
        value = getattr(result, "simulated_win_probability", None)
    if value is None:
        raise AttributeError("Monte Carlo result has no win probability field")
    return max(0.01, min(0.99, float(value)))

def hockey_selection_score(probability: float) -> float:
    """Selection likelihood proxy; expected value is tracked separately as edge."""
    return max(1.0, min(99.0, float(probability) * 100.0))


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_hash(*parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _totals_candidates(bookmakers: list[dict], min_books: int) -> list[tuple[float, str, str, float, float]]:
    """Return the best observation for each available hockey totals line."""
    by_point: dict[float, dict[str, list[float]]] = {}
    prices: dict[tuple[float, str], tuple[str, float]] = {}
    for book in bookmakers:
        book_name = str(book.get("title", "")).strip()
        raw: dict[float, dict[str, float]] = {}
        for market in book.get("markets", []):
            if market.get("key") != "totals":
                continue
            for outcome in market.get("outcomes", []):
                try:
                    point = float(outcome.get("point"))
                    price = float(outcome.get("price", 0) or 0)
                except (TypeError, ValueError):
                    continue
                side = str(outcome.get("name", "")).title()
                if side not in {"Over", "Under"} or price <= 1.01:
                    continue
                raw.setdefault(point, {})[side] = price
                current = prices.get((point, side))
                if current is None or price > current[1]:
                    prices[(point, side)] = (book_name, price)
        for point, point_prices in raw.items():
            for side, probability in no_vig_probs(point_prices).items():
                by_point.setdefault(point, {}).setdefault(side, []).append(probability)
    candidates: list[tuple[float, str, str, float, float]] = []
    for point, sides in by_point.items():
        consensus = {
            side: sum(values) / len(values)
            for side, values in sides.items()
            if len(values) >= min_books
        }
        if not consensus:
            continue
        side = max(consensus, key=consensus.get)
        bookmaker, odds = prices.get((point, side), ("", 0.0))
        if bookmaker and odds > 1.01:
            candidates.append((point, side, bookmaker, odds, consensus[side]))
    return sorted(candidates, key=lambda row: (row[4] * row[3], row[0]), reverse=True)


class HockeyModule(SportModule):
    name = "hockey"

    def _db_path(self, settings: Settings) -> Path:
        return Path(settings.db_file or os.getenv("DB_FILE", "bets.db"))

    def _connect(self, settings: Settings) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path(settings))
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _ensure_shadow_table(self, settings: Settings) -> None:
        with self._connect(settings) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sport_shadow_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                    sport TEXT NOT NULL, league TEXT NOT NULL,
                    external_event_id TEXT NOT NULL, event TEXT NOT NULL,
                    home_team TEXT, away_team TEXT, market TEXT NOT NULL,
                    selection TEXT NOT NULL, bookmaker TEXT, odds REAL NOT NULL,
                    probability REAL NOT NULL, start_time TEXT, model_version TEXT NOT NULL,
                    result TEXT NOT NULL DEFAULT 'OPEN', profit_units REAL,
                    final_score TEXT, settled_at TEXT,
                    UNIQUE(sport, external_event_id, market, model_version)
                )
            """)
            conn.commit()

    def _save_totals_shadow(self, settings: Settings, sport_key: str, event: dict, min_books: int) -> int:
        external_id = str(event.get("id", "")).strip()
        if not external_id:
            return 0
        home = str(event.get("home_team", "")).strip()
        away = str(event.get("away_team", "")).strip()
        rows = _totals_candidates(event.get("bookmakers", []), min_books)
        limit = max(1, min(int(os.getenv("HOCKEY_TOTALS_SHADOW_LINES", "2")), 4))
        with self._connect(settings) as conn:
            before = conn.total_changes
            for point, side, bookmaker, odds, probability in rows[:limit]:
                conn.execute(
                    """INSERT OR IGNORE INTO sport_shadow_candidates
                    (created_at, sport, league, external_event_id, event, home_team,
                     away_team, market, selection, bookmaker, odds, probability,
                     start_time, model_version, result)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')""",
                    (now_utc(), self.name, sport_key, external_id, f"{home} vs {away}",
                     home, away, f"totals_{point:g}", f"{side} {point:g}", bookmaker,
                     odds, probability, str(event.get("commence_time", "")),
                     "hockey_totals_shadow_v1"),
                )
            conn.commit()
            return conn.total_changes - before

    def _save_snapshot(self, settings: Settings, sport_key: str, event_name: str, home: str, away: str, bookmakers: list[dict]) -> int:
        if os.getenv("SNAPSHOT_ODDS", "1") != "1":
            return 0

        captured_at = now_utc()
        rows = []

        for bookmaker in bookmakers:
            book = str(bookmaker.get("title", ""))
            for market in bookmaker.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                for outcome in market.get("outcomes", []):
                    selection = str(outcome.get("name", ""))
                    odds = float(outcome.get("price", 0) or 0)
                    if odds <= 1.01:
                        continue
                    source_hash = make_hash(captured_at, self.name, sport_key, event_name, book, "h2h", selection, odds)
                    rows.append((captured_at, self.name, sport_key, event_name, home, away, book, "h2h", selection, odds, source_hash))

        if not rows:
            return 0

        with self._connect(settings) as conn:
            before = conn.total_changes
            conn.executemany("""
                INSERT OR IGNORE INTO sport_odds_snapshots
                (captured_at, sport, league, event, home_team, away_team, bookmaker, market, selection, odds, source_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
            return conn.total_changes - before

    def _save_bet(self, settings: Settings, bet: Bet) -> None:
        source_hash = make_hash(
            bet.sport,
            bet.external_event_id or bet.event,
            bet.market,
        )
        with closing(self._connect(settings)) as conn:
            conn.execute("""
                INSERT OR IGNORE INTO sport_bets
                (sport, league, event, home_team, away_team, market, selection, odds, prob_model, prob_market, prob_final,
                 edge, stake, bookmaker, start_time, score, external_event_id,
                 source_hash, result)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                bet.sport, bet.league, bet.event,
                bet.event.split(" vs ")[0] if " vs " in bet.event else "",
                bet.event.split(" vs ")[1] if " vs " in bet.event else "",
                bet.market, bet.selection, bet.odds, bet.prob_model, bet.prob_market, bet.prob_final,
                bet.edge, bet.stake, bet.bookmaker, bet.start_time, bet.score,
                bet.external_event_id, source_hash, "OPEN",
            ))
            conn.commit()

    def _audit(self, settings: Settings, sport_key: str, event_name: str, selection: str, bookmaker: str, odds: float,
               prob_market: float | None, edge: float | None, decision: str, reason: str) -> None:
        with self._connect(settings) as conn:
            conn.execute("""
                INSERT INTO sport_decision_audit
                (sport, league, event, selection, bookmaker, odds, prob_market, edge, decision, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (self.name, sport_key, event_name, selection, bookmaker, odds, prob_market, edge, decision, reason))

    async def scan(self, settings: Settings) -> SportResult:
        init_sport_db(settings)
        self._ensure_shadow_table(settings)

        configured_keys = os.getenv(
            "HOCKEY_SPORT_KEYS",
            ",".join(DEFAULT_HOCKEY_SPORT_KEYS),
        ).split(",")

        clean_sport_keys = [s.strip() for s in configured_keys if s.strip()]

        if os.getenv("SPORT_KEY_AUTO_DISCOVERY", "1") == "1":
            active_keys = await discover_active_sport_keys(settings.odds_api_key, ["Ice Hockey"])
            clean_sport_keys = select_hockey_sport_keys(
                clean_sport_keys,
                active_keys,
            )

        settled = await settle_sport_bets(settings=settings, sport=self.name, sport_keys=clean_sport_keys)
        updated_clv = update_closing_lines(settings, self.name)
        refresh_bookmaker_stats(settings, self.name)

        top_n = int(os.getenv("TOP_N_REPORT", "8"))
        grade_min_samples = int(os.getenv("HOCKEY_BOOKMAKER_GRADE_MIN_SAMPLES", "20"))

        bets: list[Bet] = []
        snapshots_saved = 0
        blocked = 0
        scanned_events = 0
        scanned_by_league: dict[str, int] = {}

        for sport_key in clean_sport_keys:
            data = await fetch_odds(settings.odds_api_key, sport_key, markets="h2h,totals")
            min_books = hockey_min_bookmakers(sport_key)
            scanned_by_league[sport_key] = len(data)

            for event in data:
                league = sport_key
                home = str(event.get("home_team", ""))
                away = str(event.get("away_team", ""))
                start = str(event.get("commence_time", ""))
                event_name = f"{home} vs {away}"
                bookmakers = event.get("bookmakers", [])

                scanned_events += 1
                snapshots_saved += self._save_snapshot(settings, sport_key, event_name, home, away, bookmakers)
                self._save_totals_shadow(settings, sport_key, event, min_books)

                consensus = consensus_h2h(bookmakers, min_books=min_books)
                if not consensus:
                    blocked += 1
                    self._audit(settings, sport_key, event_name, "", "", 0, None, None, "BLOCK", "no market consensus")
                    continue

                for bookmaker, selection, odds in best_outlier_prices(bookmakers):
                    prob_market = consensus.get(selection)
                    if not prob_market:
                        blocked += 1
                        self._audit(settings, sport_key, event_name, selection, bookmaker, odds, None, None, "BLOCK", "selection missing in consensus")
                        continue

                    grade = bookmaker_grade(settings, self.name, bookmaker, min_samples=grade_min_samples)
                    elo_adj = elo_adjustment(settings, self.name, home, away, selection)
                    hockey_adj = poisson_hockey_adjustment(settings, home, away, selection)

                    fallback_probability = max(
                        0.01,
                        min(0.99, prob_market + elo_adj + hockey_adj),
                    )
                    current_sport_weight = sport_weight(self.name)
                    current_bookmaker_weight = bookmaker_weight(bookmaker)
                    current_league_weight = league_weight(league)
                    mc_preview = simulate_single_bet(
                        probability=fallback_probability,
                        odds=odds,
                    )
                    probability_source = "FALLBACK"
                    probability_reason = "original hockey probability"
                    try:
                        features = MetaFeatures(
                            market_probability=prob_market,
                            elo_adjustment=elo_adj,
                            form_adjustment=0.0,
                            clv_adjustment=0.0,
                            bookmaker_grade=grade,
                            sport_weight=current_sport_weight,
                            league_weight=current_league_weight,
                            confidence=50.0,
                            monte_carlo_probability=_mc_probability(mc_preview),
                        )
                        prob_final = max(0.01, min(0.99, predict_probability(features)))
                        probability_source = "META_MODEL"
                        probability_reason = f"meta_probability={prob_final:.4f}"
                    except Exception as exc:
                        prob_final = fallback_probability
                        probability_reason = f"{type(exc).__name__}: {exc}"
                    edge = prob_final * odds - 1.0

                    if edge < settings.min_edge:
                        blocked += 1
                        self._audit(settings, sport_key, event_name, selection, bookmaker, odds, prob_market, edge, "BLOCK", f"edge below minimum; probability_source={probability_source}; probability_reason={probability_reason}")
                        continue
                    if edge > settings.max_edge:
                        blocked += 1
                        self._audit(settings, sport_key, event_name, selection, bookmaker, odds, prob_market, edge, "BLOCK", f"edge above max guard; probability_source={probability_source}; probability_reason={probability_reason}")
                        continue
                    if odds > settings.max_odds:
                        blocked += 1
                        self._audit(settings, sport_key, event_name, selection, bookmaker, odds, prob_market, edge, "BLOCK", f"odds above max odds; probability_source={probability_source}; probability_reason={probability_reason}")
                        continue

                    stake = round(kelly_stake(prob_final, odds, settings) * grade, 2)
                    if stake <= 0:
                        blocked += 1
                        self._audit(settings, sport_key, event_name, selection, bookmaker, odds, prob_market, edge, "BLOCK", f"stake <= 0; probability_source={probability_source}; probability_reason={probability_reason}")
                        continue

                    bet = Bet(
                        sport=self.name, league=league, event=event_name, market="h2h", selection=selection,
                        odds=odds, prob_model=prob_market, prob_market=prob_market, prob_final=prob_final,
                        edge=edge, stake=stake, bookmaker=bookmaker,
                        start_time=start, score=hockey_selection_score(prob_final),
                        external_event_id=str(event.get("id", "")),
                    )
                    bets.append(bet)
                    self._audit(settings, sport_key, event_name, selection, bookmaker, odds, prob_market, edge, "PASS",
                                f"bookmaker grade {grade:.2f}, elo_adj {elo_adj:.3f}, probability_source={probability_source}, probability_reason={probability_reason}")

        bets = dedupe_best_bets(bets)
        for bet in bets:
            self._save_bet(settings, bet)
        analytics = sport_analytics_report(settings, self.name)

        return SportResult(
            sport=self.name,
            mode="scan",
            bets=bets[:top_n],
            message=(
                "Hockey v12: meta-model/fallback/CLV/ELO/Poisson model. "
                f"Settled: {settled}. "
                f"CLV updated: {updated_clv}. "
                f"Events scanned: {scanned_events}. "
                f"Active leagues: {len(clean_sport_keys)}. "
                f"Events by league: {scanned_by_league}. "
                f"Snapshots saved: {snapshots_saved}. "
                f"Blocked: {blocked}. "
                f"Stored candidates: {len(bets)}.\n"
                "Totals: observation-only shadow feed (not staked).\n"
                f"{analytics}"
            ),
        )

