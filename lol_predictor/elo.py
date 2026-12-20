"""Leak-free Glicko-uncertainty, league-tier, objective, mastery, synergy & matchup tracker."""

from __future__ import annotations

import math
import pickle
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_Q = math.log(10.0) / 400.0
_G_SCALE = 3.0 * (_Q**2) / (math.pi**2)

# League-tier initial rating priors (strictly static domain knowledge, zero leakage).
LEAGUE_INITIAL_RATINGS: dict[str, float] = {
    # Tier 1A (historically strongest major regions)
    "LCK": 1590.0,
    "LPL": 1590.0,
    # Tier 1B (major regions)
    "LEC": 1530.0,
    "LCS": 1525.0,
    "LTA": 1525.0,
    "LTA N": 1525.0,
    "LTA S": 1495.0,
    "LCP": 1520.0,
    # Tier 2 (challenger / top ERL / major minor regions)
    "LCKC": 1485.0,
    "LDL": 1485.0,
    "PCS": 1485.0,
    "LMS": 1500.0,
    "VCS": 1475.0,
    "CBLOL": 1465.0,
    "LJL": 1455.0,
    "TCL": 1460.0,
    "EM": 1465.0,
    "LFL": 1460.0,
    "NACL": 1455.0,
    "LVP SL": 1455.0,
    "PRM": 1450.0,
    "NLC": 1445.0,
}

# Key synergistic duo pairs (role indices): Top+Jng, Mid+Jng, Bot+Sup
_SYNERGY_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (3, 4))


def league_prior_rating(league: str | None, default: float = 1435.0) -> float:
    if not league:
        return default
    return LEAGUE_INITIAL_RATINGS.get(league.strip(), default)


def _glicko_g(rd: float) -> float:
    return 1.0 / math.sqrt(1.0 + _G_SCALE * (rd**2))


def _glicko_expected(r_a: float, r_b: float, rd_b: float, blue_bonus: float = 0.0) -> float:
    g = _glicko_g(rd_b)
    return 1.0 / (1.0 + 10.0 ** (-g * ((r_a + blue_bonus) - r_b) / 400.0))


def _parse_day_ordinal(ts: str | None) -> int | None:
    if not ts or len(ts) < 10:
        return None
    try:
        return int(np.datetime64(ts[:10], "D").astype(np.int64))
    except ValueError:
        return None


@dataclass(frozen=True)
class EloConfig:
    """Hyperparameters for online Glicko-style ratings and decayed rolling counters."""

    initial_rating: float = 1475.0
    initial_rd: float = 180.0
    min_rd: float = 45.0
    max_rd: float = 250.0
    rd_growth_per_day: float = 1.6  # c^2 variance per day idle (sqrt applied on update)
    season_reset_alpha: float = 0.82
    season_rd_boost: float = 35.0
    rolling_wr_window: int = 20
    rolling_obj_window: int = 15
    blue_rating_bonus: float = 25.0
    counter_half_life_days: float = 540.0
    smoothing_prior: float = 10.0
    h2h_prior: float = 4.0
    synergy_prior: float = 12.0


class PreMatchEloTracker:
    """
    Computes 18 strictly pre-match features in chronological order.

    Every feature is emitted BEFORE updating any rating, buffer, or counter —
    guaranteeing zero target leakage across both random and temporal splits.
    """

    FEATURE_NAMES: tuple[str, ...] = (
        "team_glicko_diff",
        "team_glicko_prob_logit",
        "team_rd_diff",
        "player_glicko_mean_diff",
        "player_glicko_min_diff",
        "player_glicko_max_diff",
        "team_recent_wr_diff",
        "team_recent_gd15_diff",
        "team_recent_xpd15_diff",
        "team_recent_csd15_diff",
        "team_recent_dpm_diff",
        "team_recent_ft_diff",
        "team_recent_fd_diff",
        "team_exp_diff",
        "h2h_wr_diff",
        "player_champ_wr_diff",
        "lane_counter_diff",
        "duo_synergy_diff",
    )

    def __init__(self, config: EloConfig | None = None) -> None:
        self.config = config or EloConfig()
        self._team_rating: dict[str, tuple[float, float]] = {}  # name -> (r, rd)
        self._team_last_day: dict[str, int] = {}
        self._player_rating: dict[str, tuple[float, float]] = {}
        self._player_last_day: dict[str, int] = {}
        self._team_games: dict[str, int] = {}

        self._team_recent_wr: dict[str, deque[int]] = {}
        self._team_recent_gd15: dict[str, deque[float]] = {}
        self._team_recent_xpd15: dict[str, deque[float]] = {}
        self._team_recent_csd15: dict[str, deque[float]] = {}
        self._team_recent_dpm: dict[str, deque[float]] = {}
        self._team_recent_ft: dict[str, deque[float]] = {}
        self._team_recent_fd: dict[str, deque[float]] = {}

        # (team_a, team_b) -> [games, a_wins] where team_a < team_b
        self._h2h: dict[tuple[str, str], list[int]] = {}
        # Decayed counters: key -> [decayed_games, decayed_wins, last_day]
        self._player_champ: dict[tuple[str, int], list[float]] = {}
        self._lane_matchup: dict[tuple[int, int, int], list[float]] = {}
        self._duo_synergy: dict[tuple[int, int, int, int], list[float]] = {}

        self._last_year: str | None = None
        self._decay_rate = math.log(2.0) / self.config.counter_half_life_days

    def _get_team_rating(
        self, team: str, league: str | None, day: int | None
    ) -> tuple[float, float]:
        if team not in self._team_rating:
            return league_prior_rating(league, self.config.initial_rating), self.config.initial_rd
        r, rd = self._team_rating[team]
        if day is not None and team in self._team_last_day:
            idle = max(0, day - self._team_last_day[team])
            if idle > 0:
                rd = min(
                    self.config.max_rd, math.sqrt(rd**2 + (self.config.rd_growth_per_day**2) * idle)
                )
        return r, rd

    def _get_player_rating(
        self, player: str, league: str | None, day: int | None
    ) -> tuple[float, float]:
        if not player or player not in self._player_rating:
            return league_prior_rating(league, self.config.initial_rating), self.config.initial_rd
        r, rd = self._player_rating[player]
        if day is not None and player in self._player_last_day:
            idle = max(0, day - self._player_last_day[player])
            if idle > 0:
                rd = min(
                    self.config.max_rd, math.sqrt(rd**2 + (self.config.rd_growth_per_day**2) * idle)
                )
        return r, rd

    def _update_glicko(
        self,
        r: float,
        rd: float,
        opp_r: float,
        opp_rd: float,
        score: float,
        blue_bonus: float = 0.0,
    ) -> tuple[float, float]:
        g = _glicko_g(opp_rd)
        expected = 1.0 / (1.0 + 10.0 ** (-g * ((r + blue_bonus) - opp_r) / 400.0))
        d_sq_inv = (_Q**2) * (g**2) * expected * (1.0 - expected)
        inv_rd_sq = (1.0 / (rd**2)) + d_sq_inv
        new_rd_sq = 1.0 / inv_rd_sq
        new_r = r + _Q * new_rd_sq * g * (score - expected)
        new_rd = max(self.config.min_rd, min(self.config.max_rd, math.sqrt(new_rd_sq)))
        return new_r, new_rd

    def _decayed_rate(self, stat: list[float] | None, day: int | None, prior: float) -> float:
        if not stat:
            return 0.5
        g, w, last_day = stat
        if day is not None and day > last_day:
            factor = math.exp(-self._decay_rate * (day - last_day))
            g *= factor
            w *= factor
        return (w + 0.5 * prior) / (g + prior)

    def _update_decayed(self, store: dict, key: tuple, won: float, day: int | None) -> None:
        cur_day = float(day) if day is not None else 0.0
        stat = store.get(key)
        if stat is None:
            store[key] = [1.0, won, cur_day]
            return
        g, w, last_day = stat
        if day is not None and day > last_day:
            factor = math.exp(-self._decay_rate * (day - last_day))
            g *= factor
            w *= factor
        stat[0] = g + 1.0
        stat[1] = w + won
        stat[2] = max(last_day, cur_day)

    def _soft_reset_season(self) -> None:
        alpha = self.config.season_reset_alpha
        init = self.config.initial_rating
        boost = self.config.season_rd_boost
        max_rd = self.config.max_rd
        for k, (r, rd) in list(self._team_rating.items()):
            self._team_rating[k] = (init + alpha * (r - init), min(max_rd, rd + boost))
        for k, (r, rd) in list(self._player_rating.items()):
            self._player_rating[k] = (init + alpha * (r - init), min(max_rd, rd + boost))

    @staticmethod
    def _rolling_diff(
        store: dict[str, deque[float]],
        bt: str,
        rt: str,
        scale: float = 1.0,
        shrink: float = 2.0,
    ) -> float:
        b_buf = store.get(bt)
        r_buf = store.get(rt)
        b_val = sum(b_buf) / (len(b_buf) + shrink) if b_buf else 0.0
        r_val = sum(r_buf) / (len(r_buf) + shrink) if r_buf else 0.0
        return (b_val - r_val) / scale

    def _extract_row(
        self,
        bt: str,
        rt: str,
        league: str | None,
        day: int | None,
        b_p_ids: Sequence[str],
        r_p_ids: Sequence[str],
        b_champs: Sequence[int] | None,
        r_champs: Sequence[int] | None,
    ) -> np.ndarray:
        cfg = self.config
        row = np.zeros(len(self.FEATURE_NAMES), dtype=np.float32)

        b_r, b_rd = self._get_team_rating(bt, league, day)
        r_r, r_rd = self._get_team_rating(rt, league, day)
        row[0] = (b_r - r_r) / 400.0
        # Uncertainty-adjusted Glicko win probability converted to log-odds
        p_glicko = _glicko_expected(b_r, r_r, math.sqrt(b_rd**2 + r_rd**2), cfg.blue_rating_bonus)
        p_clip = max(1e-6, min(1.0 - 1e-6, p_glicko))
        row[1] = math.log(p_clip / (1.0 - p_clip))
        row[2] = (b_rd - r_rd) / 100.0

        if len(b_p_ids) == 5 and len(r_p_ids) == 5:
            b_prs = [self._get_player_rating(p, league, day)[0] for p in b_p_ids]
            r_prs = [self._get_player_rating(p, league, day)[0] for p in r_p_ids]
            row[3] = (sum(b_prs) / 5.0 - sum(r_prs) / 5.0) / 400.0
            row[4] = (min(b_prs) - min(r_prs)) / 400.0
            row[5] = (max(b_prs) - max(r_prs)) / 400.0

        b_wr_buf = self._team_recent_wr.get(bt)
        r_wr_buf = self._team_recent_wr.get(rt)
        b_wr = (sum(b_wr_buf) + 1.0) / (len(b_wr_buf) + 2.0) if b_wr_buf else 0.5
        r_wr = (sum(r_wr_buf) + 1.0) / (len(r_wr_buf) + 2.0) if r_wr_buf else 0.5
        row[6] = b_wr - r_wr

        row[7] = self._rolling_diff(self._team_recent_gd15, bt, rt, scale=1000.0)
        row[8] = self._rolling_diff(self._team_recent_xpd15, bt, rt, scale=1000.0)
        row[9] = self._rolling_diff(self._team_recent_csd15, bt, rt, scale=20.0)
        row[10] = self._rolling_diff(self._team_recent_dpm, bt, rt, scale=500.0)
        row[11] = self._rolling_diff(self._team_recent_ft, bt, rt, scale=1.0)
        row[12] = self._rolling_diff(self._team_recent_fd, bt, rt, scale=1.0)

        b_gp = self._team_games.get(bt, 0)
        r_gp = self._team_games.get(rt, 0)
        row[13] = float(np.log1p(b_gp) - np.log1p(r_gp))

        if bt and rt and bt != "Unknown" and rt != "Unknown":
            key_h2h = (bt, rt) if bt < rt else (rt, bt)
            h2h_stat = self._h2h.get(key_h2h)
            if h2h_stat:
                gh, wf = h2h_stat
                wb = wf if bt < rt else (gh - wf)
                row[14] = ((wb + 0.5 * cfg.h2h_prior) / (gh + cfg.h2h_prior)) - 0.5

        if b_champs is not None and r_champs is not None:
            mastery_sum = 0.0
            lane_sum = 0.0
            for role in range(5):
                bc = int(b_champs[role])
                rc = int(r_champs[role])
                if len(b_p_ids) == 5 and len(r_p_ids) == 5:
                    bp, rp = b_p_ids[role], r_p_ids[role]
                    bm = (
                        self._decayed_rate(
                            self._player_champ.get((bp, bc)), day, cfg.smoothing_prior
                        )
                        if bp
                        else 0.5
                    )
                    rm = (
                        self._decayed_rate(
                            self._player_champ.get((rp, rc)), day, cfg.smoothing_prior
                        )
                        if rp
                        else 0.5
                    )
                    mastery_sum += bm - rm
                if bc != rc:
                    m_key = (role, bc, rc) if bc < rc else (role, rc, bc)
                    m_stat = self._lane_matchup.get(m_key)
                    if m_stat:
                        rate_first = self._decayed_rate(m_stat, day, cfg.smoothing_prior)
                        lane_sum += (rate_first if bc < rc else (1.0 - rate_first)) - 0.5
            row[15] = mastery_sum / 5.0
            row[16] = lane_sum

            syn_sum = 0.0
            for r1, r2 in _SYNERGY_PAIRS:
                b_key = (r1, r2, int(b_champs[r1]), int(b_champs[r2]))
                r_key = (r1, r2, int(r_champs[r1]), int(r_champs[r2]))
                syn_sum += self._decayed_rate(
                    self._duo_synergy.get(b_key), day, cfg.synergy_prior
                ) - self._decayed_rate(self._duo_synergy.get(r_key), day, cfg.synergy_prior)
            row[17] = syn_sum / len(_SYNERGY_PAIRS)

        return row

    def extract_single_match_features(
        self,
        blue_team: str,
        red_team: str,
        blue_champs: Sequence[int],
        red_champs: Sequence[int],
        league: str | None = None,
        match_date: str | None = None,
        blue_players: Sequence[str] = (),
        red_players: Sequence[str] = (),
    ) -> np.ndarray:
        """Builds `(1, 18)` pre-match features for live prediction using current tracker state."""
        day = _parse_day_ordinal(match_date)
        return self._extract_row(
            blue_team,
            red_team,
            league,
            day,
            blue_players,
            red_players,
            blue_champs,
            red_champs,
        )[None, :]

    def team_snapshot(self, team: str) -> tuple[float, float, int] | None:
        """Returns `(rating, rd, games_played)` for a known team, or None."""
        if team not in self._team_rating:
            return None
        r, rd = self._team_rating[team]
        return r, rd, self._team_games.get(team, 0)

    def compute_features(
        self,
        blue_teams: Sequence[str],
        red_teams: Sequence[str],
        blue_wins: np.ndarray,
        timestamps: Sequence[str] | np.ndarray,
        blue_players: Sequence[Sequence[str]] | None = None,
        red_players: Sequence[Sequence[str]] | None = None,
        blue_champs: np.ndarray | None = None,
        red_champs: np.ndarray | None = None,
        leagues: Sequence[str | None] | None = None,
        blue_gd15: Sequence[float | None] | None = None,
        blue_xpd15: Sequence[float | None] | None = None,
        blue_csd15: Sequence[float | None] | None = None,
        blue_dpm_diff: Sequence[float | None] | None = None,
        blue_ft: Sequence[float | None] | None = None,
        blue_fd: Sequence[float | None] | None = None,
    ) -> np.ndarray:
        """Returns `(N, 18)` float32 strictly pre-match features aligned to input order."""
        n = len(blue_teams)
        features = np.zeros((n, len(self.FEATURE_NAMES)), dtype=np.float32)
        if n == 0:
            return features

        cfg = self.config
        order = np.argsort(np.asarray(timestamps, dtype=object), kind="mergesort")

        for idx in order:
            i = int(idx)
            ts = str(timestamps[i])
            year = ts[:4] if len(ts) >= 4 else ""
            if self._last_year is not None and year and year != self._last_year:
                self._soft_reset_season()
            if year:
                self._last_year = year

            day = _parse_day_ordinal(ts)
            bt = blue_teams[i]
            rt = red_teams[i]
            league = leagues[i] if leagues is not None else None
            y_val = float(blue_wins[i])
            y_int = int(y_val)
            b_p = blue_players[i] if blue_players is not None else ()
            r_p = red_players[i] if red_players is not None else ()
            b_c = blue_champs[i] if blue_champs is not None else None
            r_c = red_champs[i] if red_champs is not None else None

            features[i] = self._extract_row(bt, rt, league, day, b_p, r_p, b_c, r_c)

            # ================== STRICTLY POST-MATCH UPDATES ==================
            if bt and rt and bt != "Unknown" and rt != "Unknown":
                b_r, b_rd = self._get_team_rating(bt, league, day)
                r_r, r_rd = self._get_team_rating(rt, league, day)
                new_b_r, new_b_rd = self._update_glicko(
                    b_r, b_rd, r_r, r_rd, y_val, cfg.blue_rating_bonus
                )
                new_r_r, new_r_rd = self._update_glicko(
                    r_r, r_rd, b_r, b_rd, 1.0 - y_val, -cfg.blue_rating_bonus
                )
                self._team_rating[bt] = (new_b_r, new_b_rd)
                self._team_rating[rt] = (new_r_r, new_r_rd)
                if day is not None:
                    self._team_last_day[bt] = day
                    self._team_last_day[rt] = day

                self._team_games[bt] = self._team_games.get(bt, 0) + 1
                self._team_games[rt] = self._team_games.get(rt, 0) + 1
                self._team_recent_wr.setdefault(bt, deque(maxlen=cfg.rolling_wr_window)).append(
                    y_int
                )
                self._team_recent_wr.setdefault(rt, deque(maxlen=cfg.rolling_wr_window)).append(
                    1 - y_int
                )

                for seq, store in (
                    (blue_gd15, self._team_recent_gd15),
                    (blue_xpd15, self._team_recent_xpd15),
                    (blue_csd15, self._team_recent_csd15),
                    (blue_dpm_diff, self._team_recent_dpm),
                ):
                    if seq is not None and seq[i] is not None:
                        val = float(seq[i])  # type: ignore[arg-type]
                        store.setdefault(bt, deque(maxlen=cfg.rolling_obj_window)).append(val)
                        store.setdefault(rt, deque(maxlen=cfg.rolling_obj_window)).append(-val)

                for seq, store in (
                    (blue_ft, self._team_recent_ft),
                    (blue_fd, self._team_recent_fd),
                ):
                    if seq is not None and seq[i] is not None:
                        val = float(seq[i])  # type: ignore[arg-type]
                        store.setdefault(bt, deque(maxlen=cfg.rolling_obj_window)).append(val - 0.5)
                        store.setdefault(rt, deque(maxlen=cfg.rolling_obj_window)).append(0.5 - val)

                key_h2h = (bt, rt) if bt < rt else (rt, bt)
                h2h_stat = self._h2h.setdefault(key_h2h, [0, 0])
                h2h_stat[0] += 1
                if (bt < rt and y_int == 1) or (rt < bt and y_int == 0):
                    h2h_stat[1] += 1

            if len(b_p) == 5 and len(r_p) == 5:
                b_prs = [self._get_player_rating(p, league, day) for p in b_p]
                r_prs = [self._get_player_rating(p, league, day) for p in r_p]
                b_mean_r = sum(x[0] for x in b_prs) / 5.0
                b_mean_rd = sum(x[1] for x in b_prs) / 5.0
                r_mean_r = sum(x[0] for x in r_prs) / 5.0
                r_mean_rd = sum(x[1] for x in r_prs) / 5.0
                for p, (pr, prd) in zip(b_p, b_prs, strict=False):
                    if p:
                        self._player_rating[p] = self._update_glicko(
                            pr, prd, r_mean_r, r_mean_rd, y_val, cfg.blue_rating_bonus
                        )
                        if day is not None:
                            self._player_last_day[p] = day
                for p, (pr, prd) in zip(r_p, r_prs, strict=False):
                    if p:
                        self._player_rating[p] = self._update_glicko(
                            pr, prd, b_mean_r, b_mean_rd, 1.0 - y_val, -cfg.blue_rating_bonus
                        )
                        if day is not None:
                            self._player_last_day[p] = day

            if b_c is not None and r_c is not None:
                for role in range(5):
                    bc = int(b_c[role])
                    rc = int(r_c[role])
                    if len(b_p) == 5 and len(r_p) == 5:
                        if b_p[role]:
                            self._update_decayed(self._player_champ, (b_p[role], bc), y_val, day)
                        if r_p[role]:
                            self._update_decayed(
                                self._player_champ, (r_p[role], rc), 1.0 - y_val, day
                            )
                    if bc != rc:
                        m_key = (role, bc, rc) if bc < rc else (role, rc, bc)
                        won_first = y_val if bc < rc else (1.0 - y_val)
                        self._update_decayed(self._lane_matchup, m_key, won_first, day)
                for r1, r2 in _SYNERGY_PAIRS:
                    self._update_decayed(
                        self._duo_synergy, (r1, r2, int(b_c[r1]), int(b_c[r2])), y_val, day
                    )
                    self._update_decayed(
                        self._duo_synergy, (r1, r2, int(r_c[r1]), int(r_c[r2])), 1.0 - y_val, day
                    )

        return features

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> PreMatchEloTracker:
        with Path(path).open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
        return obj
