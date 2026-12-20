"""External esports data source abstractions and Leaguepedia Cargo API client."""

from __future__ import annotations

import html
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import requests

from lol_predictor.config import FetchConfig
from lol_predictor.domain import DataValidationError, MatchRecord, TEAM_SIZE

logger = logging.getLogger(__name__)


class DataSourceError(RuntimeError):
    """Raised when an external data source fails to return valid data."""


class MatchDataSource(ABC):
    """Abstract interface for fetching champion metadata and competitive match records."""

    @abstractmethod
    def fetch_champion_names(self) -> List[str]:
        """Returns the sorted list of canonical champion names."""

    @abstractmethod
    def fetch_matches(
        self,
        max_records: int,
        patch: Optional[str] = None,
        since_date: Optional[str] = None,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Fetches raw match dictionaries with pagination and filtering."""

    @staticmethod
    def parse_raw_match(record: Mapping[str, Any]) -> Tuple[Optional[MatchRecord], Optional[str]]:
        """Parses a raw match dictionary into `(MatchRecord, None)` or `(None, reason)`."""
        return LeaguepediaCargoClient.parse_raw_match(record)


class LeaguepediaCargoClient(MatchDataSource):
    """
    Production-minded client for the Leaguepedia MediaWiki Cargo REST API.

    Fixes issues from the previous implementation:
    - Proper Cargo single-quote escaping
    - Deterministic ORDER BY DateTime_UTC DESC pagination
    - Full match metadata (Patch, DateTime_UTC, Tournament, GameId)
    - Fixed outer/inner loop pagination termination
    - Exponential backoff for rate limits and transient network errors
    - Explicit logging and DataSourceError instead of silent `except: pass`
    """

    SCOREBOARD_FIELDS = (
        "Team1, Team2, Team1Picks, Team2Picks, Winner, "
        "Patch, DateTime_UTC, Tournament"
    )

    def __init__(
        self,
        config: Optional[FetchConfig] = None,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or FetchConfig()
        self._session = session or requests.Session()
        self._session.headers.setdefault("User-Agent", self.config.user_agent)
        self._sleep = sleep_fn

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> LeaguepediaCargoClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def escape_cargo_string(value: str) -> str:
        """Escapes single quotes for Cargo SQL-like WHERE clauses."""
        return value.replace("\\", "\\\\").replace("'", "\\'")

    def _cargo_query(
        self,
        tables: str,
        fields: str,
        where: str = "",
        order_by: str = "",
        limit: int = 500,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, str] = {
            "action": "cargoquery",
            "tables": tables,
            "fields": fields,
            "limit": str(limit),
            "offset": str(offset),
            "format": "json",
        }
        if where:
            params["where"] = where
        if order_by:
            params["order_by"] = order_by

        last_error: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self._session.get(
                    self.config.api_url,
                    params=params,
                    timeout=self.config.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                wait = self.config.base_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Cargo API request failed (offset=%d, attempt=%d/%d): %s. Retrying in %.1fs.",
                    offset,
                    attempt,
                    self.config.max_retries,
                    exc,
                    wait,
                )
                if attempt < self.config.max_retries:
                    self._sleep(wait)
                continue

            if "error" in payload:
                err = payload["error"]
                code = err.get("code", "unknown")
                if code == "ratelimited" and attempt < self.config.max_retries:
                    wait = self.config.base_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Cargo API rate limited (attempt=%d/%d). Waiting %.1fs.",
                        attempt,
                        self.config.max_retries,
                        wait,
                    )
                    self._sleep(wait)
                    continue
                raise DataSourceError(f"Cargo API error ({code}): {err.get('info', err)}")

            results = payload.get("cargoquery", [])
            return [item["title"] for item in results if isinstance(item, dict) and "title" in item]

        raise DataSourceError(
            f"Cargo API query failed after {self.config.max_retries} attempts (offset={offset})."
        ) from last_error

    def fetch_champion_names(self) -> List[str]:
        """Fetches all registered champions from the Leaguepedia Champions table."""
        rows = self._cargo_query(
            tables="Champions",
            fields="Name",
            order_by="Name ASC",
            limit=500,
        )
        names = sorted({html.unescape(row["Name"]).strip() for row in rows if row.get("Name")})
        if not names:
            raise DataSourceError("Cargo API returned an empty champion list.")
        return names

    def fetch_matches(
        self,
        max_records: int,
        patch: Optional[str] = None,
        since_date: Optional[str] = None,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetches competitive match records with complete picks and winners.

        Note: Leaguepedia stores UTC timestamps in `DateTime UTC` (alias `DateTime_UTC`).
        """
        if max_records <= 0:
            raise ValueError("max_records must be positive.")

        clauses = [
            "Team1Picks IS NOT NULL",
            "Team2Picks IS NOT NULL",
            "(Winner = '1' OR Winner = '2')",
        ]
        if patch:
            clauses.append(f"Patch = '{self.escape_cargo_string(patch)}'")
        if since_date:
            clauses.append(f"DateTime_UTC >= '{self.escape_cargo_string(since_date)}'")
        where_clause = " AND ".join(clauses)

        all_games: List[Dict[str, Any]] = []
        offset = 0
        page_size = self.config.page_size

        while len(all_games) < max_records:
            remaining = max_records - len(all_games)
            batch_limit = min(page_size, remaining)
            logger.info("Fetching Cargo matches offset=%d limit=%d", offset, batch_limit)

            page = self._cargo_query(
                tables="ScoreboardGames",
                fields=self.SCOREBOARD_FIELDS,
                where=where_clause,
                order_by="DateTime_UTC DESC",
                limit=batch_limit,
                offset=offset,
            )
            if not page:
                break

            all_games.extend(page)
            offset += len(page)
            if progress_callback is not None:
                progress_callback(len(all_games))

            if len(page) < batch_limit:
                break
            if len(all_games) < max_records and self.config.request_delay_seconds > 0:
                self._sleep(self.config.request_delay_seconds)

        logger.info("Fetched %d raw match records from Leaguepedia.", len(all_games))
        return all_games

    @staticmethod
    def parse_raw_match(record: Mapping[str, Any]) -> Tuple[Optional[MatchRecord], Optional[str]]:
        """
        Parses a raw Cargo ScoreboardGames row into a MatchRecord.

        Returns (record, None) on success or (None, reason) when invalid.
        Never coerces missing winners into Team 1 wins.
        """
        raw_t1 = str(record.get("Team1Picks") or "")
        raw_t2 = str(record.get("Team2Picks") or "")
        t1_picks = tuple(html.unescape(p).strip() for p in raw_t1.split(",") if p.strip())
        t2_picks = tuple(html.unescape(p).strip() for p in raw_t2.split(",") if p.strip())

        if len(t1_picks) != TEAM_SIZE or len(t2_picks) != TEAM_SIZE:
            return None, "incomplete"

        raw_winner = str(record.get("Winner") or "").strip()
        if raw_winner == "1":
            team1_win = 1
        elif raw_winner == "2":
            team1_win = 0
        else:
            return None, "invalid_label"

        try:
            parsed = MatchRecord(
                team1_picks=t1_picks,
                team2_picks=t2_picks,
                team1_win=team1_win,
                patch=_clean_optional_str(record.get("Patch")),
                played_at=_clean_optional_str(record.get("DateTime UTC") or record.get("DateTime_UTC")),
                team1_name=_clean_optional_str(record.get("Team1")),
                team2_name=_clean_optional_str(record.get("Team2")),
                tournament=_clean_optional_str(record.get("Tournament")),
                match_id=_clean_optional_str(record.get("GameId")),
            )
            return parsed, None
        except DataValidationError:
            return None, "invalid_record"


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
