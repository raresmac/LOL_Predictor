"""Unit tests for LeaguepediaCargoClient parsing, escaping, pagination, and retries."""

from __future__ import annotations

import unittest
from typing import Any

from lol_predictor.config import FetchConfig
from lol_predictor.data_sources import DataSourceError, LeaguepediaCargoClient


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, params: dict[str, Any], timeout: float) -> _FakeResponse:
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        return self.responses.pop(0)

    def close(self) -> None:
        pass


class TestLeaguepediaCargoClient(unittest.TestCase):
    def test_parse_raw_match_strict_winner_mapping(self) -> None:
        row_t1_win = {
            "Team1Picks": "Aatrox, Lee Sin, Ahri, Jinx, Thresh",
            "Team2Picks": "Gnar, Vi, Azir, Kai'Sa, Nautilus",
            "Winner": "1",
            "Patch": "14.15",
            "DateTime UTC": "2024-08-01 12:00:00",
        }
        rec, err = LeaguepediaCargoClient.parse_raw_match(row_t1_win)
        self.assertIsNone(err)
        assert rec is not None
        self.assertEqual(rec.team1_win, 1)
        self.assertEqual(rec.patch, "14.15")

        row_missing_winner = dict(row_t1_win, Winner="")
        rec2, err2 = LeaguepediaCargoClient.parse_raw_match(row_missing_winner)
        self.assertIsNone(rec2)
        self.assertEqual(err2, "invalid_label")

    def test_escape_cargo_string(self) -> None:
        self.assertEqual(
            LeaguepediaCargoClient.escape_cargo_string("14.1' OR '1'='1"), "14.1\\' OR \\'1\\'=\\'1"
        )

    def test_retries_on_rate_limit_and_paginates_cleanly(self) -> None:
        session = _FakeSession(
            [
                _FakeResponse({"error": {"code": "ratelimited", "info": "Slow down"}}),
                _FakeResponse(
                    {"cargoquery": [{"title": {"GameId": "1"}}, {"title": {"GameId": "2"}}]}
                ),
                _FakeResponse({"cargoquery": [{"title": {"GameId": "3"}}]}),
            ]
        )
        sleeps: list[float] = []
        client = LeaguepediaCargoClient(
            config=FetchConfig(
                page_size=2, max_retries=3, base_backoff_seconds=0.1, request_delay_seconds=0.0
            ),
            session=session,  # type: ignore[arg-type]
            sleep_fn=sleeps.append,
        )
        games = client.fetch_matches(max_records=5)
        self.assertEqual([g["GameId"] for g in games], ["1", "2", "3"])
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(session.calls[1]["params"]["offset"], "0")
        self.assertEqual(session.calls[2]["params"]["offset"], "2")

    def test_non_retryable_api_error_raises(self) -> None:
        session = _FakeSession(
            [_FakeResponse({"error": {"code": "badquery", "info": "Syntax error"}})]
        )
        client = LeaguepediaCargoClient(
            config=FetchConfig(max_retries=2),
            session=session,  # type: ignore[arg-type]
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(DataSourceError):
            client.fetch_champion_names()


if __name__ == "__main__":
    unittest.main()
