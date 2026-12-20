"""Champion vocabulary encoding and vectorized feature extraction."""

from __future__ import annotations

import html
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy import sparse

from lol_predictor.config import FeatureMode
from lol_predictor.domain import TEAM_SIZE, MatchDataset, Role


class UnknownChampionError(KeyError):
    """Raised when strict encoding encounters a champion name not in the vocabulary."""


class ChampionEncoder:
    """
    Immutable-order bidirectional mapping between canonical champion names and IDs.

    Champion IDs are zero-indexed (0..num_champions-1). Unknown champions are NEVER
    silently collapsed into champion 0 (e.g., Aatrox). Callers either receive None
    or UnknownChampionError in strict mode; neural models needing PAD/UNK reserve
    separate slots externally (e.g., index == num_champions).
    """

    DEFAULT_ALIASES: dict[str, str] = {
        "Nunu": "Nunu & Willump",
        "Wukong (MonkeyKing)": "Wukong",
    }

    def __init__(
        self,
        champion_names: Sequence[str],
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        cleaned = sorted(
            {self.normalize_name(name) for name in champion_names if name and name.strip()}
        )
        if not cleaned:
            raise ValueError("Champion vocabulary cannot be empty.")
        self._champions: tuple[str, ...] = tuple(cleaned)
        self._aliases: dict[str, str] = {**self.DEFAULT_ALIASES, **(aliases or {})}
        self._champ_to_id: dict[str, int] = {name: idx for idx, name in enumerate(self._champions)}
        # Case-insensitive fallback lookup for minor API casing differences
        self._lower_to_id: dict[str, int] = {
            name.lower(): idx for idx, name in enumerate(self._champions)
        }

    @classmethod
    def from_ordered_names(
        cls,
        champion_names: Sequence[str],
        aliases: Mapping[str, str] | None = None,
    ) -> ChampionEncoder:
        """Creates an encoder preserving exact order (e.g., when loading a saved artifact)."""
        instance = cls.__new__(cls)
        ordered = tuple(
            cls.normalize_name(name) for name in champion_names if name and name.strip()
        )
        if not ordered:
            raise ValueError("Champion vocabulary cannot be empty.")
        if len(set(ordered)) != len(ordered):
            raise ValueError("Champion vocabulary contains duplicate names.")
        instance._champions = ordered
        instance._aliases = {**cls.DEFAULT_ALIASES, **(aliases or {})}
        instance._champ_to_id = {name: idx for idx, name in enumerate(ordered)}
        instance._lower_to_id = {name.lower(): idx for idx, name in enumerate(ordered)}
        return instance

    @staticmethod
    def normalize_name(name: str) -> str:
        """Normalizes whitespace and HTML entities (e.g., 'Nunu &amp; Willump')."""
        return " ".join(html.unescape(name).strip().split())

    @property
    def champions(self) -> tuple[str, ...]:
        return self._champions

    @property
    def num_champions(self) -> int:
        return len(self._champions)

    def _resolve_name(self, name: str) -> str:
        normalized = self.normalize_name(name)
        return self._aliases.get(normalized, normalized)

    def encode_or_none(self, name: str) -> int | None:
        """Returns zero-indexed ID for a champion name, or None if unknown."""
        resolved = self._resolve_name(name)
        if resolved in self._champ_to_id:
            return self._champ_to_id[resolved]
        return self._lower_to_id.get(resolved.lower())

    def encode(self, name: str) -> int:
        """Returns zero-indexed ID for a champion name, raising UnknownChampionError if unknown."""
        idx = self.encode_or_none(name)
        if idx is None:
            raise UnknownChampionError(f"Unknown champion: {name!r}")
        return idx

    def decode(self, champion_id: int) -> str:
        """Maps a zero-indexed champion ID back to its canonical name."""
        if not 0 <= champion_id < len(self._champions):
            raise IndexError(
                f"Champion ID {champion_id} out of bounds [0, {len(self._champions) - 1}]."
            )
        return self._champions[champion_id]

    def encode_team(self, picks: Sequence[str], expected_size: int = TEAM_SIZE) -> tuple[int, ...]:
        """Encodes a team's draft picks strictly, ensuring exact team size."""
        if len(picks) != expected_size:
            raise ValueError(f"Expected {expected_size} picks, got {len(picks)}.")
        return tuple(self.encode(name) for name in picks)

    def to_dict(self) -> dict[str, object]:
        return {"champions": list(self._champions), "aliases": dict(self._aliases)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ChampionEncoder:
        champions = payload.get("champions")
        if not isinstance(champions, list) or not all(isinstance(c, str) for c in champions):
            raise ValueError("Serialized encoder must contain a list of champion name strings.")
        aliases_raw = payload.get("aliases")
        aliases = aliases_raw if isinstance(aliases_raw, dict) else None
        return cls.from_ordered_names(champions, aliases=aliases)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ChampionEncoder:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class FeatureExtractor:
    """
    Vectorized sparse feature builder supporting two complementary draft representations:

    - 'composition': shape (N, num_champions)
        +1 for Team 1 (Blue) picks, -1 for Team 2 (Red) picks.
    - 'role_aware': shape (N, 5 * num_champions)
        +1 at (role * num_champions + champ_id) for Team 1 (Blue),
        -1 at (role * num_champions + champ_id) for Team 2 (Red).
    """

    def __init__(self, num_champions: int, mode: FeatureMode = "role_aware") -> None:
        if num_champions < 1:
            raise ValueError("num_champions must be at least 1.")
        if mode not in ("composition", "role_aware"):
            raise ValueError(f"Unsupported feature mode: {mode!r}")
        self.num_champions = num_champions
        self.mode: FeatureMode = mode

    @property
    def num_features(self) -> int:
        if self.mode == "role_aware":
            return TEAM_SIZE * self.num_champions
        return self.num_champions

    def transform(self, dataset: MatchDataset) -> sparse.csr_matrix:
        """Builds a sparse CSR matrix from a MatchDataset."""
        if dataset.num_champions != self.num_champions:
            raise ValueError(
                f"Dataset num_champions ({dataset.num_champions}) does not match "
                f"extractor num_champions ({self.num_champions})."
            )
        if self.mode == "role_aware" and not dataset.has_role_order:
            raise ValueError("Feature mode 'role_aware' requires a role-ordered dataset.")
        return self.transform_arrays(dataset.team1_ids, dataset.team2_ids)

    def transform_arrays(self, team1_ids: np.ndarray, team2_ids: np.ndarray) -> sparse.csr_matrix:
        """Vectorized conversion of (N, 5) team ID arrays into a sparse CSR feature matrix."""
        n_samples = team1_ids.shape[0]
        if n_samples == 0:
            return sparse.csr_matrix((0, self.num_features), dtype=np.float32)

        rows = np.repeat(np.arange(n_samples, dtype=np.int32), TEAM_SIZE)
        if self.mode == "role_aware":
            role_offsets = (np.arange(TEAM_SIZE, dtype=np.int32) * self.num_champions)[None, :]
            t1_cols = (team1_ids + role_offsets).ravel()
            t2_cols = (team2_ids + role_offsets).ravel()
        else:
            t1_cols = team1_ids.ravel()
            t2_cols = team2_ids.ravel()

        all_rows = np.concatenate([rows, rows])
        all_cols = np.concatenate([t1_cols, t2_cols])
        all_vals = np.concatenate(
            [
                np.ones(n_samples * TEAM_SIZE, dtype=np.float32),
                -np.ones(n_samples * TEAM_SIZE, dtype=np.float32),
            ]
        )

        return sparse.csr_matrix(
            (all_vals, (all_rows, all_cols)),
            shape=(n_samples, self.num_features),
            dtype=np.float32,
        )

    def feature_name(self, feature_index: int, champion_names: Sequence[str] = ()) -> str:
        """Returns a human-readable label for a feature column index."""
        if not 0 <= feature_index < self.num_features:
            raise IndexError(
                f"Feature index {feature_index} out of bounds [0, {self.num_features - 1}]."
            )
        if self.mode == "role_aware":
            role_idx, champ_id = divmod(feature_index, self.num_champions)
            champ_label = (
                champion_names[champ_id] if champ_id < len(champion_names) else f"Champ#{champ_id}"
            )
            return f"{Role(role_idx).label}: {champ_label}"
        return (
            champion_names[feature_index]
            if feature_index < len(champion_names)
            else f"Champ#{feature_index}"
        )

    def feature_names(self, champion_names: Sequence[str] = ()) -> list[str]:
        return [self.feature_name(i, champion_names) for i in range(self.num_features)]

    @staticmethod
    def build_fallback_champion_list() -> tuple[str, ...]:
        """Static offline fallback list of champions (sorted). Used only when requested."""
        champs: Iterable[str] = (
            "Aatrox",
            "Ahri",
            "Akali",
            "Akshan",
            "Alistar",
            "Ambessa",
            "Amumu",
            "Anivia",
            "Annie",
            "Aphelios",
            "Ashe",
            "Aurelion Sol",
            "Aurora",
            "Azir",
            "Bard",
            "Bel'Veth",
            "Blitzcrank",
            "Brand",
            "Braum",
            "Briar",
            "Caitlyn",
            "Camille",
            "Cassiopeia",
            "Cho'Gath",
            "Corki",
            "Darius",
            "Diana",
            "Dr. Mundo",
            "Draven",
            "Ekko",
            "Elise",
            "Evelynn",
            "Ezreal",
            "Fiddlesticks",
            "Fiora",
            "Fizz",
            "Galio",
            "Gangplank",
            "Garen",
            "Gnar",
            "Gragas",
            "Graves",
            "Gwen",
            "Hecarim",
            "Heimerdinger",
            "Hwei",
            "Illaoi",
            "Irelia",
            "Ivern",
            "Janna",
            "Jarvan IV",
            "Jax",
            "Jayce",
            "Jhin",
            "Jinx",
            "K'Sante",
            "Kai'Sa",
            "Kalista",
            "Karma",
            "Karthus",
            "Kassadin",
            "Katarina",
            "Kayle",
            "Kayn",
            "Kennen",
            "Kha'Zix",
            "Kindred",
            "Kled",
            "Kog'Maw",
            "LeBlanc",
            "Lee Sin",
            "Leona",
            "Lillia",
            "Lissandra",
            "Lucian",
            "Lulu",
            "Lux",
            "Malphite",
            "Malzahar",
            "Maokai",
            "Master Yi",
            "Mel",
            "Milio",
            "Miss Fortune",
            "Mordekaiser",
            "Morgana",
            "Naafiri",
            "Nami",
            "Nasus",
            "Nautilus",
            "Neeko",
            "Nidalee",
            "Nilah",
            "Nocturne",
            "Nunu & Willump",
            "Olaf",
            "Orianna",
            "Ornn",
            "Pantheon",
            "Poppy",
            "Pyke",
            "Qiyana",
            "Quinn",
            "Rakan",
            "Rammus",
            "Rek'Sai",
            "Rell",
            "Renata Glasc",
            "Renekton",
            "Rengar",
            "Riven",
            "Rumble",
            "Ryze",
            "Samira",
            "Sejuani",
            "Senna",
            "Seraphine",
            "Sett",
            "Shaco",
            "Shen",
            "Shyvana",
            "Singed",
            "Sion",
            "Sivir",
            "Skarner",
            "Smolder",
            "Sona",
            "Soraka",
            "Swain",
            "Sylas",
            "Syndra",
            "Tahm Kench",
            "Taliyah",
            "Talon",
            "Taric",
            "Teemo",
            "Thresh",
            "Tristana",
            "Trundle",
            "Tryndamere",
            "Twisted Fate",
            "Twitch",
            "Udyr",
            "Urgot",
            "Varus",
            "Vayne",
            "Veigar",
            "Vel'Koz",
            "Vex",
            "Vi",
            "Viego",
            "Viktor",
            "Vladimir",
            "Volibear",
            "Warwick",
            "Wukong",
            "Xayah",
            "Xerath",
            "Xin Zhao",
            "Yasuo",
            "Yone",
            "Yorick",
            "Yuumi",
            "Zac",
            "Zed",
            "Zeri",
            "Ziggs",
            "Zilean",
            "Zoe",
            "Zyra",
        )
        return tuple(sorted(champs))
