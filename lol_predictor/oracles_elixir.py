"""Fast streaming loader for Oracle's Elixir professional LoL match CSV files."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

from lol_predictor.domain import (
    TEAM_SIZE,
    DataQualityReport,
    DataValidationError,
    MatchDataset,
)
from lol_predictor.elo import PreMatchEloTracker
from lol_predictor.encoding import ChampionEncoder
from lol_predictor.reworks import ChampionReworkTracker

logger = logging.getLogger(__name__)

_ROLE_MAP: dict[str, int] = {
    "top": 0,
    "jng": 1,
    "mid": 2,
    "bot": 3,
    "sup": 4,
}


class OraclesElixirLoader:
    """
    Loads one or more Oracle's Elixir CSV files (or a directory of them) into a
    validated, role-ordered, rework-era-aware MatchDataset with 18 leak-free
    pre-match features (Glicko ratings, league priors, GD/XPD/CSD@15, DPM,
    first tower/dragon, H2H, player mastery, lane counters, duo synergy).
    """

    def __init__(
        self,
        use_rework_eras: bool = True,
        drop_duplicates: bool = True,
        drop_mirror_picks: bool = True,
        rework_tracker: ChampionReworkTracker | None = None,
    ) -> None:
        self.use_rework_eras = use_rework_eras
        self.drop_duplicates = drop_duplicates
        self.drop_mirror_picks = drop_mirror_picks
        self.rework_tracker = rework_tracker or ChampionReworkTracker()
        self.last_tracker_: PreMatchEloTracker | None = None
        self.last_encoder_: ChampionEncoder | None = None

    @staticmethod
    def discover_csv_files(path: str | Path) -> list[Path]:
        target = Path(path)
        if target.is_file():
            return [target]
        if target.is_dir():
            files = sorted(target.glob("*OraclesElixir*.csv"))
            if not files:
                files = sorted(target.glob("*.csv"))
            return files
        raise FileNotFoundError(f"Oracle's Elixir path not found: {target}")

    @staticmethod
    def _parse_optional_float(raw: str | None) -> float | None:
        if raw is None:
            return None
        text = raw.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def load(
        self,
        path: str | Path,
        min_year: int | None = None,
        max_year: int | None = None,
    ) -> tuple[MatchDataset, DataQualityReport]:
        files = self.discover_csv_files(path)
        if not files:
            raise FileNotFoundError(f"No CSV files found under '{path}'.")

        games: dict[str, dict[str, object]] = {}
        game_source_file: dict[str, str] = {}
        skipped_duplicate_game_keys: set[tuple[str, str]] = set()
        dropped_incomplete = 0
        dropped_invalid_label = 0
        dropped_mirror = 0
        dropped_duplicates = 0

        for csv_path in files:
            src_name = csv_path.name
            logger.info("Reading Oracle's Elixir file: %s", src_name)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    pos = (row.get("position") or "").strip().lower()
                    if pos != "team" and pos not in _ROLE_MAP:
                        continue

                    if min_year is not None or max_year is not None:
                        try:
                            year_val = int((row.get("year") or "").strip())
                        except ValueError:
                            continue
                        if min_year is not None and year_val < min_year:
                            continue
                        if max_year is not None and year_val > max_year:
                            continue

                    game_id = (row.get("gameid") or "").strip()
                    side = (row.get("side") or "").strip().lower()
                    if not game_id or side not in ("blue", "red"):
                        continue

                    first_file = game_source_file.get(game_id)
                    if first_file is not None and first_file != src_name:
                        if self.drop_duplicates:
                            dup_key = (game_id, src_name)
                            if dup_key not in skipped_duplicate_game_keys:
                                skipped_duplicate_game_keys.add(dup_key)
                                dropped_duplicates += 1
                            continue
                    else:
                        game_source_file[game_id] = src_name

                    entry = games.get(game_id)
                    if entry is None:
                        entry = {
                            "blue": [None] * TEAM_SIZE,
                            "red": [None] * TEAM_SIZE,
                            "blue_players": [""] * TEAM_SIZE,
                            "red_players": [""] * TEAM_SIZE,
                            "blue_team": "",
                            "red_team": "",
                            "blue_win": None,
                            "league": (row.get("league") or "").strip() or None,
                            "blue_gd15": None,
                            "blue_xpd15": None,
                            "blue_csd15": None,
                            "blue_dpm": None,
                            "red_dpm": None,
                            "blue_ft": None,
                            "blue_fd": None,
                            "date": (row.get("date") or "").strip(),
                            "patch": (row.get("patch") or "").strip() or None,
                        }
                        games[game_id] = entry

                    if pos == "team":
                        team_name = (row.get("teamname") or "").strip()
                        if team_name:
                            entry[f"{side}_team"] = team_name
                        sign = 1.0 if side == "blue" else -1.0
                        for col, key in (
                            ("golddiffat15", "blue_gd15"),
                            ("xpdiffat15", "blue_xpd15"),
                            ("csdiffat15", "blue_csd15"),
                        ):
                            val = self._parse_optional_float(row.get(col))
                            if val is not None:
                                entry[key] = sign * val
                        dpm = self._parse_optional_float(row.get("dpm"))
                        if dpm is not None:
                            entry[f"{side}_dpm"] = dpm
                        ft = self._parse_optional_float(row.get("firsttower"))
                        if ft is not None:
                            entry["blue_ft"] = ft if side == "blue" else (1.0 - ft)
                        fd = self._parse_optional_float(row.get("firstdragon"))
                        if fd is not None:
                            entry["blue_fd"] = fd if side == "blue" else (1.0 - fd)
                        res = (row.get("result") or "").strip()
                        if side == "blue" and res in ("0", "1"):
                            entry["blue_win"] = int(res)
                        elif side == "red" and res in ("0", "1") and entry["blue_win"] is None:
                            entry["blue_win"] = 1 - int(res)
                        continue

                    champ = (row.get("champion") or "").strip()
                    if not champ:
                        continue

                    role_idx = _ROLE_MAP[pos]
                    entry[side][role_idx] = champ  # type: ignore[index]
                    player_key = (row.get("playerid") or "").strip() or (
                        row.get("playername") or ""
                    ).strip()
                    if player_key:
                        entry[f"{side}_players"][role_idx] = player_key  # type: ignore[index]
                    team_name = (row.get("teamname") or "").strip()
                    if team_name:
                        entry[f"{side}_team"] = team_name

                    res = (row.get("result") or "").strip()
                    if side == "blue" and res in ("0", "1"):
                        entry["blue_win"] = int(res)
                    elif side == "red" and res in ("0", "1") and entry["blue_win"] is None:
                        entry["blue_win"] = 1 - int(res)

        if not games:
            raise DataValidationError(f"No valid game rows parsed from '{path}'.")

        raw_records: list[tuple] = []
        champ_vocab: set[str] = set()

        for entry in games.values():
            blue: list[str | None] = entry["blue"]  # type: ignore[assignment]
            red: list[str | None] = entry["red"]  # type: ignore[assignment]
            blue_win: int | None = entry["blue_win"]  # type: ignore[assignment]
            date_str = str(entry["date"] or "")
            if any(c is None for c in blue) or any(c is None for c in red) or not date_str:
                dropped_incomplete += 1
                continue
            if blue_win not in (0, 1):
                dropped_invalid_label += 1
                continue

            blue_clean = self._normalize_picks(blue, date_str)
            red_clean = self._normalize_picks(red, date_str)
            if self.drop_mirror_picks and len(set(blue_clean + red_clean)) != TEAM_SIZE * 2:
                dropped_mirror += 1
                continue

            champ_vocab.update(blue_clean)
            champ_vocab.update(red_clean)

            b_dpm = entry["blue_dpm"]
            r_dpm = entry["red_dpm"]
            dpm_diff = (
                (float(b_dpm) - float(r_dpm)) if (b_dpm is not None and r_dpm is not None) else None
            )  # type: ignore[arg-type]

            raw_records.append(
                (
                    blue_clean,
                    red_clean,
                    tuple(entry["blue_players"]),  # type: ignore[arg-type]
                    tuple(entry["red_players"]),  # type: ignore[arg-type]
                    blue_win,
                    date_str,
                    entry["patch"],
                    str(entry["blue_team"] or "Unknown"),
                    str(entry["red_team"] or "Unknown"),
                    entry["league"],
                    entry["blue_gd15"],
                    entry["blue_xpd15"],
                    entry["blue_csd15"],
                    dpm_diff,
                    entry["blue_ft"],
                    entry["blue_fd"],
                )
            )

        if not raw_records:
            raise DataValidationError(f"No complete 5v5 games remained after validating '{path}'.")

        encoder = ChampionEncoder(sorted(champ_vocab))
        n = len(raw_records)
        t1_ids = np.empty((n, TEAM_SIZE), dtype=np.int32)
        t2_ids = np.empty((n, TEAM_SIZE), dtype=np.int32)
        y = np.empty(n, dtype=np.float32)
        timestamps = np.empty(n, dtype=object)
        patches: list[str | None] = []
        blue_teams: list[str] = []
        red_teams: list[str] = []
        b_players_all: list[tuple[str, ...]] = []
        r_players_all: list[tuple[str, ...]] = []
        leagues_all: list[str | None] = []
        gd15_all: list[float | None] = []
        xpd15_all: list[float | None] = []
        csd15_all: list[float | None] = []
        dpm_all: list[float | None] = []
        ft_all: list[float | None] = []
        fd_all: list[float | None] = []

        for i, rec in enumerate(raw_records):
            (
                b_picks,
                r_picks,
                b_pl,
                r_pl,
                b_win,
                date_str,
                patch_val,
                b_team,
                r_team,
                league,
                gd15,
                xpd15,
                csd15,
                dpm_diff,
                ft,
                fd,
            ) = rec
            t1_ids[i] = [encoder.encode(c) for c in b_picks]
            t2_ids[i] = [encoder.encode(c) for c in r_picks]
            y[i] = float(b_win)
            timestamps[i] = date_str
            patches.append(patch_val)
            blue_teams.append(b_team)
            red_teams.append(r_team)
            b_players_all.append(b_pl)
            r_players_all.append(r_pl)
            leagues_all.append(league)
            gd15_all.append(gd15)
            xpd15_all.append(xpd15)
            csd15_all.append(csd15)
            dpm_all.append(dpm_diff)
            ft_all.append(ft)
            fd_all.append(fd)

        tracker = PreMatchEloTracker()
        extra_features = tracker.compute_features(
            blue_teams=blue_teams,
            red_teams=red_teams,
            blue_wins=y,
            timestamps=timestamps,
            blue_players=b_players_all,
            red_players=r_players_all,
            blue_champs=t1_ids,
            red_champs=t2_ids,
            leagues=leagues_all,
            blue_gd15=gd15_all,
            blue_xpd15=xpd15_all,
            blue_csd15=csd15_all,
            blue_dpm_diff=dpm_all,
            blue_ft=ft_all,
            blue_fd=fd_all,
        )
        self.last_tracker_ = tracker
        self.last_encoder_ = encoder

        notes = (
            f"Loaded {len(files)} Oracle's Elixir CSV file(s).",
            f"Champion rework eras enabled: {self.use_rework_eras} "
            f"({encoder.num_champions} total era tokens).",
            f"Computed {extra_features.shape[1]} strictly pre-match features "
            "(Glicko, league tiers, GD/XPD/CSD@15, DPM, FT/FD, H2H, mastery, counters, "
            "duo synergy).",
        )
        dataset = MatchDataset(
            team1_ids=t1_ids,
            team2_ids=t2_ids,
            y=y,
            num_champions=encoder.num_champions,
            champion_names=encoder.champions,
            has_role_order=True,
            timestamps=timestamps,
            patches=tuple(patches),
            extra_features=extra_features,
            extra_feature_names=PreMatchEloTracker.FEATURE_NAMES,
            metadata={
                "source_format": "oracles_elixir_csv",
                "files": [f.name for f in files],
                "use_rework_eras": self.use_rework_eras,
            },
        )
        report = DataQualityReport(
            source=str(path),
            total_raw=len(games) + dropped_duplicates,
            valid_count=len(dataset),
            dropped_incomplete=dropped_incomplete,
            dropped_invalid_label=dropped_invalid_label,
            dropped_mirror_picks=dropped_mirror,
            dropped_duplicates=dropped_duplicates,
            has_role_order=True,
            has_timestamps=True,
            has_champion_names=True,
            blue_win_rate=dataset.blue_win_rate,
            notes=notes,
        )
        return dataset, report

    def _normalize_picks(self, picks: list[str | None], date_str: str) -> tuple[str, ...]:
        cleaned: list[str] = []
        for raw in picks:
            assert raw is not None
            name = ChampionEncoder.normalize_name(raw)
            if name == "Nunu":
                name = "Nunu & Willump"
            if self.use_rework_eras:
                name = self.rework_tracker.resolve(name, date_str)
            cleaned.append(name)
        return tuple(cleaned)
