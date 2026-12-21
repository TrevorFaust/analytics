"""Save historical PPR ADP and the weekly skill-player scores the draft test uses.

Average draft position comes from Fantasy Football Calculator mock drafts.
Weekly points come from the nflverse player-week file already cached for this app.
The live page reads the board written here. It does not download on open.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from pathlib import Path

import pandas

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache" / "weekly_player_stats.parquet"
DATA = ROOT / "data" / "draft"
ADP_PATH = DATA / "adp.parquet"
WEEKS_PATH = DATA / "weeks.parquet"
BOARD_PATH = DATA / "board.parquet"

SEASONS = list(range(2015, 2026))
SKILL = ("QB", "RB", "WR", "TE")
ADP_URL = "https://fantasyfootballcalculator.com/api/v1/adp/ppr?teams=12&year={year}&position=all"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def say(message: str) -> None:
    print(message, flush=True)


def norm_name(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("'", "").replace(".", "").replace("-", " ")
    text = SUFFIX.sub(" ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


ALIASES = {
    "hollywood brown": "marquise brown",
    "charles johnson": "charles d johnson",
    "joshua palmer": "josh palmer",
    "william fuller": "will fuller",
    "gabriel davis": "gabe davis",
}


def fetch_adp(year: int) -> pandas.DataFrame:
    request = urllib.request.Request(ADP_URL.format(year=year), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=45) as response:
        payload = json.load(response)
    if payload.get("status") != "Success":
        raise RuntimeError(f"ADP {year}: {payload.get('status')}")
    rows = []
    for player in payload["players"]:
        position = "K" if player["position"] == "PK" else player["position"]
        rows.append(
            {
                "season": year,
                "name": player["name"],
                "position": position,
                "team": player.get("team"),
                "adp": float(player["adp"]),
                "stdev": float(player["stdev"]) if player.get("stdev") is not None else 4.0,
                "times_drafted": int(player.get("times_drafted") or 0),
                "bye": player.get("bye"),
                "adp_formatted": player.get("adp_formatted"),
            }
        )
    frame = pandas.DataFrame(rows)
    meta = payload.get("meta") or {}
    say(
        f"ADP {year}: {len(frame)} players, "
        f"{meta.get('total_drafts')} drafts, {meta.get('start_date')} to {meta.get('end_date')}"
    )
    return frame


def load_weeks() -> pandas.DataFrame:
    if not CACHE.exists():
        raise FileNotFoundError(
            "Weekly player stats are missing. Run cache_nfl_data.py first."
        )
    weekly = pandas.read_parquet(
        CACHE,
        columns=[
            "player_id",
            "player_display_name",
            "position",
            "season",
            "week",
            "season_type",
            "team",
            "fantasy_points_ppr",
        ],
    )
    weekly = weekly.loc[
        weekly["season"].isin(SEASONS)
        & weekly["season_type"].eq("REG")
        & weekly["week"].between(1, 14)
        & weekly["position"].isin(SKILL)
    ].copy()
    weekly["fantasy_points_ppr"] = weekly["fantasy_points_ppr"].fillna(0.0)
    weekly["name_key"] = weekly["player_display_name"].map(norm_name)
    return weekly


def load_any_position_weeks() -> pandas.DataFrame:
    weekly = pandas.read_parquet(
        CACHE,
        columns=[
            "player_id",
            "player_display_name",
            "position",
            "season",
            "week",
            "season_type",
            "team",
            "fantasy_points_ppr",
        ],
    )
    weekly = weekly.loc[
        weekly["season"].isin(SEASONS)
        & weekly["season_type"].eq("REG")
        & weekly["week"].between(1, 14)
    ].copy()
    weekly["fantasy_points_ppr"] = weekly["fantasy_points_ppr"].fillna(0.0)
    weekly["name_key"] = weekly["player_display_name"].map(norm_name)
    return weekly


def season_players(weeks: pandas.DataFrame) -> pandas.DataFrame:
    totals = (
        weeks.groupby(["season", "player_id", "player_display_name", "position", "name_key"], as_index=False)
        .agg(points=("fantasy_points_ppr", "sum"), games=("week", "nunique"), team=("team", "last"))
    )
    return totals


def match_board(
    adp: pandas.DataFrame,
    players: pandas.DataFrame,
    weeks: pandas.DataFrame,
    any_weeks: pandas.DataFrame,
) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    boards = []
    unmatched_rows = []
    for season in SEASONS:
        season_adp = adp.loc[adp["season"].eq(season) & adp["position"].isin(SKILL)].copy()
        season_adp["name_key"] = season_adp["name"].map(lambda name: ALIASES.get(norm_name(name), norm_name(name)))
        pool = players.loc[players["season"].eq(season)].copy()
        by_name_pos = pool.drop_duplicates(["name_key", "position"])
        merged = season_adp.merge(
            by_name_pos,
            on=["name_key", "position"],
            how="left",
            suffixes=("", "_nfl"),
        )
        missing = merged["player_id"].isna()
        if missing.any():
            by_name = pool.drop_duplicates(["name_key"])
            fallback = season_adp.loc[missing.to_numpy(), ["name_key"]].merge(
                by_name, on="name_key", how="left"
            )
            merged.loc[missing, "player_id"] = fallback["player_id"].to_numpy()
            merged.loc[missing, "player_display_name"] = fallback["player_display_name"].to_numpy()
            merged.loc[missing, "points"] = fallback["points"].to_numpy()
            merged.loc[missing, "games"] = fallback["games"].to_numpy()
            merged.loc[missing, "team_nfl"] = fallback["team"].to_numpy()

        matched = merged.loc[merged["player_id"].notna()].copy()
        missed = merged.loc[merged["player_id"].isna()].copy()
        if not missed.empty:
            any_pool = (
                any_weeks.loc[any_weeks["season"].eq(season)]
                .groupby(["player_id", "player_display_name", "name_key"], as_index=False)
                .agg(points=("fantasy_points_ppr", "sum"), games=("week", "nunique"), team=("team", "last"))
            )
            recovered = []
            still = []
            for row in missed.itertuples(index=False):
                hit = any_pool.loc[any_pool["name_key"].eq(row.name_key)]
                if hit.empty:
                    still.append(row)
                    continue
                found = hit.iloc[0]
                recovered.append(
                    {
                        "season": season,
                        "name": row.name,
                        "position": row.position,
                        "team": found.team,
                        "adp": row.adp,
                        "stdev": row.stdev,
                        "times_drafted": row.times_drafted,
                        "player_id": found.player_id,
                        "player_display_name": found.player_display_name,
                        "points": found.points,
                        "games": found.games,
                        "source": "adp",
                    }
                )
                extra = any_weeks.loc[
                    any_weeks["season"].eq(season) & any_weeks["player_id"].eq(found.player_id)
                ].copy()
                extra["position"] = row.position
                weeks = pandas.concat([weeks, extra], ignore_index=True)
            if recovered:
                matched = pandas.concat([matched, pandas.DataFrame(recovered)], ignore_index=True)
                say(f"  recovered {season}: " + ", ".join(item["name"] for item in recovered))
            missed = pandas.DataFrame(still) if still else missed.iloc[0:0]
        unmatched_rows.append(missed[["season", "name", "position", "adp"]] if not missed.empty else pandas.DataFrame(columns=["season", "name", "position", "adp"]))
        if not missed.empty:
            zeros = []
            for row in missed.itertuples(index=False):
                zeros.append(
                    {
                        "season": season,
                        "name": row.name,
                        "position": row.position,
                        "team": row.team,
                        "adp": row.adp,
                        "stdev": row.stdev,
                        "times_drafted": row.times_drafted,
                        "bye": row.bye,
                        "adp_formatted": row.adp_formatted,
                        "name_key": row.name_key,
                        "player_id": f"adp:{season}:{row.name_key}",
                        "player_display_name": row.name,
                        "points": 0.0,
                        "games": 0,
                        "source": "adp",
                    }
                )
            matched = pandas.concat([matched, pandas.DataFrame(zeros)], ignore_index=True)

        used = set(matched["player_id"])
        prior = players.loc[players["season"].eq(season - 1), ["player_id", "points"]].rename(
            columns={"points": "prior_points"}
        )
        leftover = pool.loc[~pool["player_id"].isin(used)].merge(prior, on="player_id", how="left")
        leftover["prior_points"] = leftover["prior_points"].fillna(0.0)
        leftover = leftover.sort_values(["prior_points", "points"], ascending=False)
        fill_adp = float(season_adp["adp"].max()) + 1.0 if not season_adp.empty else 180.0
        fillers = []
        for offset, row in enumerate(leftover.itertuples(index=False), start=1):
            fillers.append(
                {
                    "season": season,
                    "name": row.player_display_name,
                    "position": row.position,
                    "team": row.team,
                    "adp": fill_adp + offset,
                    "stdev": 12.0,
                    "times_drafted": 0,
                    "bye": None,
                    "adp_formatted": None,
                    "name_key": row.name_key,
                    "player_id": row.player_id,
                    "player_display_name": row.player_display_name,
                    "points": row.points,
                    "games": row.games,
                    "source": "fill",
                }
            )
        matched["source"] = "adp"
        if "team_nfl" in matched.columns:
            matched["team"] = matched["team_nfl"].fillna(matched["team"])
        keep = [
            "season",
            "name",
            "position",
            "team",
            "adp",
            "stdev",
            "times_drafted",
            "player_id",
            "player_display_name",
            "points",
            "games",
            "source",
        ]
        board = pandas.concat([matched[keep], pandas.DataFrame(fillers)[keep]], ignore_index=True)
        board = board.sort_values(["adp", "name"]).drop_duplicates("player_id")
        boards.append(board)
        hit = int((matched["source"] == "adp").sum()) if "source" in matched else len(matched)
        say(
            f"Board {season}: {hit} ADP skill players matched, "
            f"{len(missed)} unmatched, {len(fillers)} filled from the weekly file"
        )
        early_miss = missed.loc[missed["adp"] <= 160]
        if not early_miss.empty:
            names = ", ".join(
                f"{row.name} ({row.position} {row.adp:.0f})"
                for row in early_miss.head(8).itertuples(index=False)
            )
            say(f"  unmatched inside pick 160: {names}")

    board = pandas.concat(boards, ignore_index=True)
    unmatched = pandas.concat(
        [frame for frame in unmatched_rows if frame is not None and not frame.empty],
        ignore_index=True,
    ) if any(frame is not None and not frame.empty for frame in unmatched_rows) else pandas.DataFrame(
        columns=["season", "name", "position", "adp"]
    )
    unmatched.to_parquet(DATA / "unmatched.parquet", index=False)
    weeks = weeks.drop_duplicates(["season", "player_id", "week"])
    return board, weeks


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    adp = pandas.concat([fetch_adp(year) for year in SEASONS], ignore_index=True)
    adp.to_parquet(ADP_PATH, index=False)
    weeks = load_weeks()
    any_weeks = load_any_position_weeks()
    players = season_players(weeks)
    board, weeks = match_board(adp, players, weeks, any_weeks)
    weeks.to_parquet(WEEKS_PATH, index=False)
    say(f"Weeks: {len(weeks):,} skill rows -> {WEEKS_PATH.name}")
    board.to_parquet(BOARD_PATH, index=False)
    say(f"Board: {len(board):,} rows -> {BOARD_PATH.name}")
    from draft import publish_draft

    publish_draft()


if __name__ == "__main__":
    main()
