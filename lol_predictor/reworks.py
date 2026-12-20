"""Champion rework (VGU / major midscope) registry for era-aware draft modeling.

Because a major rework fundamentally replaces a champion's kit, treating pre-rework
and post-rework games as the same champion corrupts both overall winrate estimates
and head-to-head matchup statistics. This module maps `(champion, match_date)` to an
era-specific identifier such as `"Aatrox"` vs `"Aatrox (v2:2018)"`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChampionRework:
    """Represents a major rework/VGU effective on `rework_date` (YYYY-MM-DD)."""

    champion: str
    rework_date: str
    label: str = ""

    @property
    def era_name(self) -> str:
        suffix = self.label or self.rework_date[:7]
        return f"{self.champion} ({suffix})"


# Curated list of major VGUs & kit-defining reworks in League of Legends history.
MAJOR_REWORKS: tuple[ChampionRework, ...] = (
    ChampionRework("Sion", "2014-10-09", "v2:2014"),
    ChampionRework("Gangplank", "2015-07-22", "v2:2015"),
    ChampionRework("Fiora", "2015-08-05", "v2:2015"),
    ChampionRework("Poppy", "2015-12-09", "v2:2015"),
    ChampionRework("Shen", "2016-01-27", "v2:2016"),
    ChampionRework("Taric", "2016-04-20", "v2:2016"),
    ChampionRework("Yorick", "2016-09-07", "v2:2016"),
    ChampionRework("Warwick", "2017-01-25", "v2:2017"),
    ChampionRework("Galio", "2017-03-22", "v2:2017"),
    ChampionRework("Urgot", "2017-07-26", "v2:2017"),
    ChampionRework("Evelynn", "2017-10-11", "v2:2017"),
    ChampionRework("Swain", "2018-02-07", "v2:2018"),
    ChampionRework("Irelia", "2018-04-04", "v2:2018"),
    ChampionRework("Aatrox", "2018-06-27", "v2:2018"),
    ChampionRework("Akali", "2018-07-31", "v2:2018"),
    ChampionRework("Nunu & Willump", "2018-08-29", "v2:2018"),
    ChampionRework("Kayle", "2019-03-06", "v2:2019"),
    ChampionRework("Mordekaiser", "2019-06-12", "v2:2019"),
    ChampionRework("Pantheon", "2019-08-14", "v2:2019"),
    ChampionRework("Fiddlesticks", "2020-04-01", "v2:2020"),
    ChampionRework("Volibear", "2020-05-27", "v2:2020"),
    ChampionRework("Dr. Mundo", "2021-06-09", "v2:2021"),
    ChampionRework("Tahm Kench", "2021-06-23", "v2:2021"),
    ChampionRework("Udyr", "2022-08-24", "v2:2022"),
    ChampionRework("Aurelion Sol", "2023-02-08", "v2:2023"),
    ChampionRework("Skarner", "2024-04-03", "v2:2024"),
    ChampionRework("Viktor", "2024-12-11", "v2:2024"),
)


class ChampionReworkTracker:
    """Applies era versioning to champion names based on match date."""

    def __init__(self, reworks: Sequence[ChampionRework] = MAJOR_REWORKS) -> None:
        by_champ: dict[str, list[ChampionRework]] = {}
        for rw in reworks:
            by_champ.setdefault(rw.champion, []).append(rw)
        for entries in by_champ.values():
            entries.sort(key=lambda r: r.rework_date)
        self._by_champ = by_champ

    def resolve(self, champion: str, match_date: str | None) -> str:
        """Returns the era-versioned champion name for a given match date (YYYY-MM-DD...)."""
        if not match_date or champion not in self._by_champ:
            return champion
        date_key = match_date[:10]
        era = champion
        for rw in self._by_champ[champion]:
            if date_key >= rw.rework_date:
                era = rw.era_name
            else:
                break
        return era

    def tracked_champions(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_champ.keys()))


def compute_exponential_time_weights(
    timestamps: Sequence[str] | np.ndarray,
    half_life_days: float = 365.0,
    min_weight: float = 0.02,
) -> np.ndarray:
    """Computes normalized exponential recency weights with the given half-life in days.

    Most recent match gets weight ~1.0; a match `half_life_days` older gets ~0.5.
    Weights are normalized to have mean 1.0 so L2 regularization scale stays comparable
    across different half-lives and dataset sizes.
    """
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive.")
    n = len(timestamps)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    # Parse ISO date prefix YYYY-MM-DD to numpy datetime64[D]
    days = np.array([str(ts)[:10] for ts in timestamps], dtype="datetime64[D]")
    max_day = days.max()
    age_days = (max_day - days).astype(np.float64)
    age_days = np.maximum(age_days, 0.0)

    decay_rate = np.log(2.0) / half_life_days
    weights = np.exp(-decay_rate * age_days)
    weights = np.maximum(weights, min_weight)
    weights /= float(np.mean(weights))
    return weights


def format_rework_impact_table(
    team1_ids: np.ndarray,
    team2_ids: np.ndarray,
    y: np.ndarray,
    champion_names: Sequence[str],
    reworks: Sequence[ChampionRework] = MAJOR_REWORKS,
) -> str:
    """Computes before-vs-after winrates for reworked champions in an era-tagged dataset."""
    name_to_id = {name: i for i, name in enumerate(champion_names)}
    games = np.zeros(len(champion_names), dtype=np.int64)
    wins = np.zeros(len(champion_names), dtype=np.int64)

    for col in range(team1_ids.shape[1]):
        np.add.at(games, team1_ids[:, col], 1)
        np.add.at(wins, team1_ids[:, col], y.astype(np.int64))
        np.add.at(games, team2_ids[:, col], 1)
        np.add.at(wins, team2_ids[:, col], (1 - y.astype(np.int64)))

    rows: list[tuple[str, str, int, float, int, float, float]] = []
    for rw in reworks:
        pre_id = name_to_id.get(rw.champion)
        post_id = name_to_id.get(rw.era_name)
        if pre_id is None or post_id is None:
            continue
        pre_n, post_n = int(games[pre_id]), int(games[post_id])
        if pre_n == 0 or post_n == 0:
            continue
        pre_wr = wins[pre_id] / pre_n
        post_wr = wins[post_id] / post_n
        rows.append((rw.champion, rw.rework_date, pre_n, pre_wr, post_n, post_wr, post_wr - pre_wr))

    if not rows:
        return "No rework before/after pairs found in this dataset."

    rows.sort(key=lambda r: abs(r[6]), reverse=True)
    header = (
        f"{'Champion':<16} {'Date':<10} {'Pre N':>7} {'Pre WR':>7} "
        f"{'Post N':>7} {'Post WR':>8} {'Delta':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for champ, dt, pre_n, pre_wr, post_n, post_wr, delta in rows:
        lines.append(
            f"{champ:<16} {dt:<10} {pre_n:>7,} {pre_wr * 100:>6.2f}% "
            f"{post_n:>7,} {post_wr * 100:>7.2f}% {delta * 100:>+6.2f}%"
        )
    return "\n".join(lines)


def format_rework_matchup_shifts(
    team1_ids: np.ndarray,
    team2_ids: np.ndarray,
    y: np.ndarray,
    champion_names: Sequence[str],
    min_games: int = 25,
    top_k: int = 15,
    reworks: Sequence[ChampionRework] = MAJOR_REWORKS,
) -> str:
    """Finds the biggest pre- vs post-rework winrate swings against specific lane opponents."""
    name_to_id = {name: i for i, name in enumerate(champion_names)}
    # matchup[(champ_id, opp_id)] = [games, wins]
    matchups: dict[tuple[int, int], list[int]] = {}
    n = len(y)
    y_int = y.astype(np.int64)

    for i in range(n):
        t1_won = int(y_int[i])
        for role in range(team1_ids.shape[1]):
            c1 = int(team1_ids[i, role])
            c2 = int(team2_ids[i, role])
            st1 = matchups.setdefault((c1, c2), [0, 0])
            st1[0] += 1
            st1[1] += t1_won
            st2 = matchups.setdefault((c2, c1), [0, 0])
            st2[0] += 1
            st2[1] += 1 - t1_won

    shifts: list[tuple[str, str, int, float, int, float, float]] = []
    for rw in reworks:
        pre_id = name_to_id.get(rw.champion)
        post_id = name_to_id.get(rw.era_name)
        if pre_id is None or post_id is None:
            continue
        for opp_id, opp_name in enumerate(champion_names):
            if opp_id in (pre_id, post_id):
                continue
            pre_st = matchups.get((pre_id, opp_id))
            post_st = matchups.get((post_id, opp_id))
            if not pre_st or not post_st:
                continue
            if pre_st[0] < min_games or post_st[0] < min_games:
                continue
            pre_wr = pre_st[1] / pre_st[0]
            post_wr = post_st[1] / post_st[0]
            shifts.append(
                (rw.champion, opp_name, pre_st[0], pre_wr, post_st[0], post_wr, post_wr - pre_wr)
            )

    if not shifts:
        return f"No rework matchup pairs met min_games={min_games}."

    shifts.sort(key=lambda r: abs(r[6]), reverse=True)
    header = (
        f"{'Reworked Champ':<16} {'vs Opponent':<22} {'Pre N':>6} {'Pre WR':>7} "
        f"{'Post N':>6} {'Post WR':>8} {'Delta':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for champ, opp, pre_n, pre_wr, post_n, post_wr, delta in shifts[:top_k]:
        lines.append(
            f"{champ:<16} {opp:<22} {pre_n:>6,} {pre_wr * 100:>6.2f}% "
            f"{post_n:>6,} {post_wr * 100:>7.2f}% {delta * 100:>+6.2f}%"
        )
    return "\n".join(lines)
