"""Command-line interface for inspecting datasets, building data, and training models."""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lol_predictor.config import FetchConfig, SplitConfig, TrainingConfig
from lol_predictor.data_sources import LeaguepediaCargoClient
from lol_predictor.domain import TEAM_SIZE, MatchDataset
from lol_predictor.evaluation import ModelEvaluator
from lol_predictor.oracles_elixir import OraclesElixirLoader
from lol_predictor.pipeline import DatasetBuilderPipeline, TrainingPipeline
from lol_predictor.preprocessing import DatasetSplitter
from lol_predictor.reworks import (
    ChampionReworkTracker,
    format_rework_impact_table,
    format_rework_matchup_shifts,
)
from lol_predictor.storage import JsonDatasetRepository


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s | %(name)s | %(message)s",
    )


def _cmd_train(args: argparse.Namespace) -> int:
    split_cfg = SplitConfig(
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=not args.no_stratify,
        temporal=args.temporal,
    )
    train_cfg = TrainingConfig(random_state=args.seed)
    pipeline = TrainingPipeline(
        splitter=DatasetSplitter(split_cfg),
        training_config=train_cfg,
    )

    target = Path(args.dataset)
    if target.is_dir() or target.suffix.lower() == ".csv":
        loader = OraclesElixirLoader(use_rework_eras=not args.no_reworks)
        dataset, report = loader.load(target, min_year=args.min_year)
        result = pipeline.run_on_dataset(
            dataset,
            report,
            save_best_path=args.save_model,
            half_life_days=args.half_life_days,
        )
        if (
            args.save_model
            and loader.last_tracker_ is not None
            and loader.last_encoder_ is not None
        ):
            state_path = Path(f"{args.save_model}.state.pkl")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with state_path.open("wb") as handle:
                pickle.dump(
                    {
                        "tracker": loader.last_tracker_,
                        "encoder": loader.last_encoder_,
                        "rework_tracker": loader.rework_tracker,
                        "use_rework_eras": loader.use_rework_eras,
                    },
                    handle,
                )
            print(f"Saved live prediction state to: {state_path}")
    else:
        dataset, report = pipeline.repository.load(target)
        result = pipeline.run_on_dataset(
            dataset,
            report,
            save_best_path=args.save_model,
            half_life_days=args.half_life_days,
        )

    print("=== Dataset Quality Report ===")
    print(result.dataset_report.format_summary())
    print(
        f"\nSplit ({result.split.strategy}, seed={result.split.random_state}): "
        f"train={len(result.split.train):,}, val={len(result.split.val):,}, "
        f"test={len(result.split.test):,}"
    )

    print("\n=== Test Set Model Comparison (sorted by Log-Loss, lower is better) ===")
    print(
        ModelEvaluator.format_comparison_table(
            result.metrics,
            baseline_name="Majority / Blue-Side Baseline",
        )
    )

    if result.skipped_models:
        print("\nSkipped optional models:")
        for model_name, reason in result.skipped_models:
            print(f"  - {model_name}: {reason}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from lol_predictor.models.baselines import LogisticRegressionPredictor

    loader = OraclesElixirLoader(use_rework_eras=not args.no_reworks)
    dataset, report = loader.load(args.dataset, min_year=args.min_year)
    print("=== Dataset Quality Report ===")
    print(report.format_summary())

    print("\n=== Champion Rework Impact (Pre vs Post Rework Winrate) ===")
    print(
        format_rework_impact_table(
            dataset.team1_ids,
            dataset.team2_ids,
            dataset.y,
            dataset.champion_names,
        )
    )

    print("\n=== Biggest Rework Lane-Matchup Shifts (vs Specific Opponents) ===")
    print(
        format_rework_matchup_shifts(
            dataset.team1_ids,
            dataset.team2_ids,
            dataset.y,
            dataset.champion_names,
            min_games=25,
            top_k=args.top_k,
        )
    )

    model = LogisticRegressionPredictor(feature_mode="role_aware", l2_strength=10.0)
    model.fit(dataset)
    pos, neg = model.top_champions(top_k=args.top_k)
    print(f"\n=== Top {args.top_k} Strongest Role-Champion Picks (Log-Odds) ===")
    for name, w in pos:
        print(f"  {name:<30} {w:>+7.4f}")
    print(f"\n=== Top {args.top_k} Weakest Role-Champion Picks (Log-Odds) ===")
    for name, w in neg:
        print(f"  {name:<30} {w:>+7.4f}")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    from lol_predictor.domain import Role
    from lol_predictor.models.base import BaseMatchPredictor

    role_lookup = {
        "top": Role.TOP,
        "jng": Role.JUNGLE,
        "jungle": Role.JUNGLE,
        "mid": Role.MID,
        "bot": Role.BOT,
        "adc": Role.BOT,
        "sup": Role.SUPPORT,
        "support": Role.SUPPORT,
    }
    target_role = role_lookup.get(args.role.strip().lower())
    if target_role is None:
        raise ValueError(f"Unknown role {args.role!r}. Use one of: top, jng, mid, bot, sup.")
    target_side = args.side.strip().lower()
    if target_side not in ("blue", "red"):
        raise ValueError("side must be 'blue' or 'red'.")

    model_path = Path(args.model)
    state_path = Path(args.state or f"{args.model}.state.pkl")
    if not model_path.exists() or not state_path.exists():
        raise FileNotFoundError(
            f"Missing model or state file ({model_path}, {state_path}). "
            "Run `python main.py train data/ --temporal --save-model models/best.pkl` first."
        )

    model = BaseMatchPredictor.load(model_path)
    with state_path.open("rb") as handle:
        state = pickle.load(handle)
    tracker = state["tracker"]
    encoder = state["encoder"]
    rework_tracker: ChampionReworkTracker = state.get("rework_tracker") or ChampionReworkTracker()
    use_reworks = bool(state.get("use_rework_eras", True))

    def _resolve_active_name(name: str) -> str:
        norm = encoder.normalize_name(name)
        if norm == "Nunu":
            norm = "Nunu & Willump"
        return rework_tracker.resolve(norm, args.date) if use_reworks else norm

    def _parse_partial(raw_csv: str) -> list[int | None]:
        if not raw_csv.strip():
            return [None] * TEAM_SIZE
        parts = [p.strip() for p in raw_csv.split(",")]
        if len(parts) != TEAM_SIZE:
            raise ValueError(
                f"Expected {TEAM_SIZE} comma-separated slots (use '?' for empty), "
                f"got {len(parts)}: {raw_csv!r}"
            )
        out: list[int | None] = []
        for p in parts:
            if not p or p in ("?", "-", "_", "none", "None"):
                out.append(None)
            else:
                out.append(encoder.encode(_resolve_active_name(p)))
        return out

    b_slots = _parse_partial(args.blue_picks)
    r_slots = _parse_partial(args.red_picks)
    banned_ids = {
        encoder.encode(_resolve_active_name(b))
        for b in (args.bans.split(",") if args.bans else [])
        if b.strip()
    }
    taken_ids = {x for x in (b_slots + r_slots) if x is not None} | banned_ids

    # Build active-era candidate list (skip pre-rework tokens for args.date).
    base_names = {name.split(" (v2:")[0] for name in encoder.champions}
    candidate_ids: list[int] = []
    candidate_names: list[str] = []
    for base in sorted(base_names):
        active = _resolve_active_name(base)
        cid = encoder.encode_or_none(active)
        if cid is None or cid in taken_ids:
            continue
        candidate_ids.append(cid)
        candidate_names.append(base)

    # Optionally restrict candidates to champions with history in target_role.
    if args.only_role_viable and hasattr(tracker, "_duo_synergy"):
        role_seen: set[int] = set()
        r_idx = int(target_role)
        for key in tracker._lane_matchup:
            if key[0] == r_idx:
                role_seen.add(key[1])
                role_seen.add(key[2])
        filtered = [
            (cid, name)
            for cid, name in zip(candidate_ids, candidate_names, strict=False)
            if cid in role_seen
        ]
        if filtered:
            candidate_ids = [c for c, _ in filtered]
            candidate_names = [n for _, n in filtered]

    if not candidate_ids:
        raise ValueError("No eligible candidate champions remain after filtering picks/bans.")

    # Fill any other unfilled '?' slots with a consistent placeholder
    # (slot 0 of candidates' non-taken list).
    filler_id = candidate_ids[0]
    base_b = [x if x is not None else filler_id for x in b_slots]
    base_r = [x if x is not None else filler_id for x in r_slots]
    other_unfilled = sum(
        1
        for s, lst in (("blue", b_slots), ("red", r_slots))
        for idx, val in enumerate(lst)
        if val is None and not (s == target_side and idx == int(target_role))
    )

    m = len(candidate_ids)
    t1_batch = np.tile(np.asarray(base_b, dtype=np.int32), (m, 1))
    t2_batch = np.tile(np.asarray(base_r, dtype=np.int32), (m, 1))
    extras = np.empty((m, len(tracker.FEATURE_NAMES)), dtype=np.float32)

    for i, cid in enumerate(candidate_ids):
        if target_side == "blue":
            t1_batch[i, int(target_role)] = cid
        else:
            t2_batch[i, int(target_role)] = cid
        extras[i] = tracker.extract_single_match_features(
            blue_team=args.blue_team,
            red_team=args.red_team,
            blue_champs=t1_batch[i].tolist(),
            red_champs=t2_batch[i].tolist(),
            league=args.league,
            match_date=args.date,
        )[0]

    batch_ds = MatchDataset(
        team1_ids=t1_batch,
        team2_ids=t2_batch,
        y=np.zeros(m, dtype=np.float32),
        num_champions=encoder.num_champions,
        champion_names=encoder.champions,
        has_role_order=True,
        extra_features=extras,
        extra_feature_names=tracker.FEATURE_NAMES,
    )
    blue_probs = np.clip(model.predict_proba(batch_ds), 0.0, 1.0)
    side_probs = blue_probs if target_side == "blue" else (1.0 - blue_probs)
    baseline_prob = float(np.median(side_probs))

    ranked = sorted(
        zip(candidate_names, side_probs, strict=False), key=lambda x: x[1], reverse=True
    )
    print(
        f"=== Top {args.top_k} {target_side.capitalize()} {target_role.label} Recommendations ==="
    )
    print(f"Model: {model.name} | Candidates evaluated: {m}")
    if other_unfilled > 0:
        print(f"Note: {other_unfilled} other '?' slot(s) were filled neutrally for scoring.")
    print(f"Median candidate win prob ({target_side.capitalize()}): {baseline_prob * 100:.2f}%\n")
    print(f"{'Rank':>4}  {'Champion':<20} {'Win Prob':>9}  {'Delta vs Med':>12}")
    print("-" * 52)
    for rank, (name, prob) in enumerate(ranked[: args.top_k], start=1):
        print(f"{rank:>4}  {name:<20} {prob * 100:>8.2f}%  {(prob - baseline_prob) * 100:>+11.2f}%")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from lol_predictor.models.base import BaseMatchPredictor

    model_path = Path(args.model)
    state_path = Path(args.state or f"{args.model}.state.pkl")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not state_path.exists():
        raise FileNotFoundError(
            f"Prediction state file not found: {state_path}. "
            "Train with `python main.py train data/ --temporal --save-model models/best.pkl` first."
        )

    model = BaseMatchPredictor.load(model_path)
    with state_path.open("rb") as handle:
        state = pickle.load(handle)
    tracker = state["tracker"]
    encoder = state["encoder"]
    rework_tracker: ChampionReworkTracker = state.get("rework_tracker") or ChampionReworkTracker()
    use_reworks = bool(state.get("use_rework_eras", True))

    def _encode_picks(raw_csv: str) -> list[int]:
        raw_list = [p.strip() for p in raw_csv.split(",") if p.strip()]
        if len(raw_list) != TEAM_SIZE:
            raise ValueError(
                f"Expected {TEAM_SIZE} comma-separated picks, got {len(raw_list)}: {raw_csv!r}"
            )
        ids = []
        for name in raw_list:
            norm = encoder.normalize_name(name)
            if norm == "Nunu":
                norm = "Nunu & Willump"
            if use_reworks:
                norm = rework_tracker.resolve(norm, args.date)
            ids.append(encoder.encode(norm))
        return ids

    b_ids = _encode_picks(args.blue_picks)
    r_ids = _encode_picks(args.red_picks)
    extra = tracker.extract_single_match_features(
        blue_team=args.blue_team,
        red_team=args.red_team,
        blue_champs=b_ids,
        red_champs=r_ids,
        league=args.league,
        match_date=args.date,
    )
    single = MatchDataset(
        team1_ids=np.asarray([b_ids], dtype=np.int32),
        team2_ids=np.asarray([r_ids], dtype=np.int32),
        y=np.zeros(1, dtype=np.float32),
        num_champions=encoder.num_champions,
        champion_names=encoder.champions,
        has_role_order=True,
        extra_features=extra,
        extra_feature_names=tracker.FEATURE_NAMES,
    )
    p_blue = float(np.clip(model.predict_proba(single)[0], 0.0, 1.0))
    winner = args.blue_team if p_blue >= 0.5 else args.red_team

    print("=== Live Match Prediction ===")
    print(f"Model: {model.name}")
    b_snap = tracker.team_snapshot(args.blue_team)
    r_snap = tracker.team_snapshot(args.red_team)
    b_info = (
        f" (Glicko {b_snap[0]:.0f} ± {b_snap[1]:.0f}, {b_snap[2]}g)" if b_snap else " (unseen team)"
    )
    r_info = (
        f" (Glicko {r_snap[0]:.0f} ± {r_snap[1]:.0f}, {r_snap[2]}g)" if r_snap else " (unseen team)"
    )
    print(f"Blue: {args.blue_team}{b_info}")
    print(f"Red:  {args.red_team}{r_info}")
    print(
        f"Win Probability -> {args.blue_team}: {p_blue * 100:.2f}% | "
        f"{args.red_team}: {(1.0 - p_blue) * 100:.2f}%"
    )
    print(f"Predicted Winner: {winner}")

    factors = model.explain_match(single, encoder.champions, top_k=6)
    if factors:
        print("\nTop Driving Factors (Blue log-odds):")
        for fname, contrib in factors:
            print(f"  {fname:<32} {contrib:>+7.4f}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.dataset)
    if target.is_dir() or target.suffix.lower() == ".csv":
        dataset, report = OraclesElixirLoader().load(target)
    else:
        repo = JsonDatasetRepository()
        dataset, report = repo.load(target)
    print("=== Dataset Quality Report ===")
    print(report.format_summary())
    print(f"Champion vocabulary size: {dataset.num_champions}")
    print(f"Total valid samples: {len(dataset):,}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    fetch_cfg = FetchConfig(page_size=args.page_size, request_delay_seconds=args.delay)
    with LeaguepediaCargoClient(config=fetch_cfg) as client:
        builder = DatasetBuilderPipeline(data_source=client)
        saved_path, report = builder.build(
            max_records=args.max_records,
            output_path=args.output,
            raw_output_path=None if args.no_raw else args.raw_output,
            patch=args.patch,
            since_date=args.since_date,
        )
    print("=== Dataset Build Complete ===")
    print(report.format_summary())
    print(f"Saved encoded v2 dataset to: {saved_path}")
    print(f"Train with: python main.py {saved_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lol-predictor",
        description="League of Legends competitive draft outcome predictor.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Train and benchmark models on a dataset.")
    train_p.add_argument(
        "dataset",
        nargs="?",
        default="withRole.txt",
        help="Path to a v2 JSON dataset or legacy withRole.txt (default: withRole.txt).",
    )
    train_p.add_argument("--val-size", type=float, default=0.15, help="Validation fraction.")
    train_p.add_argument("--test-size", type=float, default=0.15, help="Test fraction.")
    train_p.add_argument("--seed", type=int, default=42, help="Random seed for splitting/training.")
    train_p.add_argument(
        "--temporal", action="store_true", help="Split chronologically by match timestamp."
    )
    train_p.add_argument(
        "--no-stratify", action="store_true", help="Disable stratified random split."
    )
    train_p.add_argument(
        "--save-model", type=str, default=None, help="Optional path to save the best model."
    )
    train_p.add_argument(
        "--half-life-days",
        type=float,
        default=365.0,
        help="Recency decay half-life in days (default: 365).",
    )
    train_p.add_argument(
        "--no-reworks", action="store_true", help="Disable champion rework-era versioning."
    )
    train_p.add_argument(
        "--min-year",
        type=int,
        default=None,
        help="Optional minimum year when loading Oracle's Elixir CSVs.",
    )
    train_p.set_defaults(func=_cmd_train)

    inspect_p = subparsers.add_parser("inspect", help="Validate and inspect a dataset file.")
    inspect_p.add_argument("dataset", help="Path to a dataset file.")
    inspect_p.set_defaults(func=_cmd_inspect)

    analyze_p = subparsers.add_parser(
        "analyze", help="Show rework impact and strongest role-champion picks."
    )
    analyze_p.add_argument(
        "dataset", nargs="?", default="data/", help="Path to Oracle's Elixir CSV or directory."
    )
    analyze_p.add_argument(
        "--top-k", type=int, default=15, help="Number of top/bottom picks to display."
    )
    analyze_p.add_argument(
        "--min-year", type=int, default=None, help="Optional minimum year filter."
    )
    analyze_p.add_argument(
        "--no-reworks", action="store_true", help="Disable rework-era versioning."
    )
    analyze_p.set_defaults(func=_cmd_analyze)

    predict_p = subparsers.add_parser(
        "predict", help="Predict an upcoming 5v5 match using a saved model and state."
    )
    predict_p.add_argument(
        "--model", type=str, default="models/best.pkl", help="Path to saved model."
    )
    predict_p.add_argument(
        "--state", type=str, default=None, help="Optional path to saved .state.pkl."
    )
    predict_p.add_argument("--blue-team", type=str, required=True, help="Blue side team name.")
    predict_p.add_argument("--red-team", type=str, required=True, help="Red side team name.")
    predict_p.add_argument(
        "--blue-picks", type=str, required=True, help="5 comma-separated Blue picks (Top..Sup)."
    )
    predict_p.add_argument(
        "--red-picks", type=str, required=True, help="5 comma-separated Red picks (Top..Sup)."
    )
    predict_p.add_argument(
        "--league", type=str, default=None, help="Optional league code (e.g. LCK, LEC, LPL)."
    )
    predict_p.add_argument(
        "--date",
        type=str,
        default="2026-12-20",
        help="Match date YYYY-MM-DD (default: 2026-12-20).",
    )
    predict_p.set_defaults(func=_cmd_predict)

    rec_p = subparsers.add_parser(
        "recommend", help="Recommend the best champion for a role given a partial/full draft."
    )
    rec_p.add_argument("--model", type=str, default="models/best.pkl", help="Path to saved model.")
    rec_p.add_argument("--state", type=str, default=None, help="Optional path to saved .state.pkl.")
    rec_p.add_argument(
        "--side", type=str, required=True, choices=["blue", "red"], help="Side you are picking for."
    )
    rec_p.add_argument(
        "--role", type=str, required=True, help="Role to fill: top, jng, mid, bot, sup."
    )
    rec_p.add_argument(
        "--blue-picks",
        type=str,
        default="",
        help="5 comma-separated Blue picks (use '?' for empty slots).",
    )
    rec_p.add_argument(
        "--red-picks",
        type=str,
        default="",
        help="5 comma-separated Red picks (use '?' for empty slots).",
    )
    rec_p.add_argument(
        "--bans", type=str, default="", help="Optional comma-separated banned champions."
    )
    rec_p.add_argument("--blue-team", type=str, default="Unknown", help="Optional Blue team name.")
    rec_p.add_argument("--red-team", type=str, default="Unknown", help="Optional Red team name.")
    rec_p.add_argument("--league", type=str, default=None, help="Optional league code.")
    rec_p.add_argument("--date", type=str, default="2026-12-20", help="Match date YYYY-MM-DD.")
    rec_p.add_argument(
        "--top-k", type=int, default=10, help="Number of recommendations to display."
    )
    rec_p.add_argument(
        "--only-role-viable",
        action="store_true",
        help="Restrict to champions seen in that role historically.",
    )
    rec_p.set_defaults(func=_cmd_recommend)

    build_p = subparsers.add_parser(
        "build-dataset", help="Fetch matches from Leaguepedia Cargo API."
    )
    build_p.add_argument(
        "--max-records",
        type=int,
        default=20000,
        help="Maximum number of match records to download (default: 20000).",
    )
    build_p.add_argument(
        "--patch", type=str, default=None, help="Optional patch filter (e.g. 14.15)."
    )
    build_p.add_argument(
        "--since-date", type=str, default=None, help="Optional UTC date filter (YYYY-MM-DD)."
    )
    build_p.add_argument(
        "--page-size", type=int, default=500, help="Records per Cargo API page (max 500)."
    )
    build_p.add_argument("--delay", type=float, default=0.5, help="Seconds between API requests.")
    build_p.add_argument(
        "--output", type=str, default="data/expanded_dataset.json", help="Encoded v2 output path."
    )
    build_p.add_argument(
        "--raw-output", type=str, default="data/raw_matches.json", help="Raw named matches path."
    )
    build_p.add_argument(
        "--no-raw", action="store_true", help="Skip saving raw named match records."
    )
    build_p.set_defaults(func=_cmd_build)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return int(args.func(args))
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1


def train_main(argv: Sequence[str] | None = None) -> int:
    """Backward-compatible wrapper for `python main.py [dataset]`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in (
        "train",
        "inspect",
        "analyze",
        "predict",
        "recommend",
        "build-dataset",
        "-h",
        "--help",
    ):
        return main(raw)
    return main(["train", *raw])


def build_dataset_main(argv: Sequence[str] | None = None) -> int:
    """Backward-compatible wrapper for `python build_dataset.py [max_records]`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0].isdigit():
        raw = ["--max-records", raw[0], *raw[1:]]
    return main(["build-dataset", *raw])
