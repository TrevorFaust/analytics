"""Does waiting on a quarterback beat a league that drafts the consensus board?

The rule is written here before the simulation. One team in a 12-team PPR snake
does not take a quarterback until round 10. The other eleven take the board,
with a little noise from each player's ADP spread. Starter points from weeks
1 through 14 decide the season. The main test is 2015 through 2024. The same
rule is then applied to 2025.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy
import pandas
from scipy import stats

import published

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "draft"
BOARD_PATH = DATA / "board.parquet"
WEEKS_PATH = DATA / "weeks.parquet"
PUBLISHED = DATA / "published" / "draft.pkl"
VERSION = 1

# Frozen before any league was scored.
TEAMS = 12
ROUNDS = 13
LATE_QB_ROUND = 10
WEEKS = tuple(range(1, 15))
PLAYOFF_TEAMS = 6
SIMS_PER_SLOT = 6
MAIN_SEASONS = tuple(range(2015, 2025))
HOLD_SEASON = 2025
SEED = 201510
NOISE = 0.45
STARTERS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
FLEX = ("RB", "WR", "TE")
CAPS = {"QB": 2, "RB": 6, "WR": 6, "TE": 3}
ROSTER_SIZE = ROUNDS


@dataclass
class SeasonBoard:
    season: int
    names: numpy.ndarray
    positions: numpy.ndarray
    adp: numpy.ndarray
    stdev: numpy.ndarray
    points: numpy.ndarray
    bye: numpy.ndarray
    source: numpy.ndarray


def files_ready() -> bool:
    return BOARD_PATH.exists() and WEEKS_PATH.exists()


def load_bundle():
    return published.read(PUBLISHED, VERSION)


def team_byes(weeks: pandas.DataFrame) -> dict[tuple[int, str], set[int]]:
    played = (
        weeks.groupby(["season", "team", "week"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    byes: dict[tuple[int, str], set[int]] = {}
    for (season, team), group in played.groupby(["season", "team"]):
        seen = set(int(week) for week in group["week"])
        byes[(int(season), str(team))] = {week for week in WEEKS if week not in seen}
    return byes


def build_season(board: pandas.DataFrame, weeks: pandas.DataFrame, season: int) -> SeasonBoard:
    season_board = board.loc[board["season"].eq(season)].sort_values(["adp", "name"]).reset_index(drop=True)
    season_weeks = weeks.loc[weeks["season"].eq(season)]
    byes = team_byes(weeks.loc[weeks["season"].eq(season)])
    points = numpy.zeros((len(season_board), len(WEEKS)), dtype=float)
    bye = numpy.zeros((len(season_board), len(WEEKS)), dtype=bool)
    week_index = {week: i for i, week in enumerate(WEEKS)}
    lookup = {
        (row.player_id, int(row.week)): float(row.fantasy_points_ppr)
        for row in season_weeks.itertuples(index=False)
    }
    teams = (
        season_weeks.sort_values("week")
        .groupby("player_id")["team"]
        .last()
        .to_dict()
    )
    for i, row in season_board.iterrows():
        team = teams.get(row.player_id, row.team)
        team_bye = byes.get((season, str(team)), set())
        for week, col in week_index.items():
            bye[i, col] = week in team_bye
            points[i, col] = lookup.get((row.player_id, week), 0.0)
    return SeasonBoard(
        season=season,
        names=season_board["player_display_name"].fillna(season_board["name"]).to_numpy(),
        positions=season_board["position"].to_numpy(),
        adp=season_board["adp"].to_numpy(dtype=float),
        stdev=season_board["stdev"].fillna(4.0).to_numpy(dtype=float),
        points=points,
        bye=bye,
        source=season_board["source"].to_numpy(),
    )


def snake_team(pick: int) -> int:
    rnd = pick // TEAMS
    slot = pick % TEAMS
    if rnd % 2 == 0:
        return slot
    return TEAMS - 1 - slot


def counts_of(roster: list[int], positions: numpy.ndarray) -> dict[str, int]:
    counts = {pos: 0 for pos in STARTERS}
    for player in roster:
        counts[str(positions[player])] += 1
    return counts


def needs_starter(counts: dict[str, int], position: str) -> bool:
    return counts[position] < STARTERS[position]


def can_take(counts: dict[str, int], position: str, picks_left: int, late: bool, round_no: int) -> bool:
    if counts[position] >= CAPS[position]:
        return False
    if late and position == "QB" and round_no < LATE_QB_ROUND:
        return False
    starters_short = sum(max(STARTERS[pos] - counts[pos], 0) for pos in STARTERS)
    if late and counts["QB"] == 0 and round_no >= LATE_QB_ROUND:
        return position == "QB" or starters_short <= picks_left
    if starters_short >= picks_left:
        return needs_starter(counts, position)
    return True


def choose_player(
    available: numpy.ndarray,
    board: SeasonBoard,
    roster: list[int],
    round_no: int,
    late: bool,
    noisy: numpy.ndarray,
) -> int:
    counts = counts_of(roster, board.positions)
    picks_left = ROUNDS - len(roster)
    if late and counts["QB"] == 0 and round_no >= LATE_QB_ROUND:
        qb_pool = [player for player in available if board.positions[player] == "QB"]
        if qb_pool:
            return min(qb_pool, key=lambda player: noisy[player])
    ranked = sorted(available, key=lambda player: noisy[player])
    for player in ranked:
        position = str(board.positions[player])
        if can_take(counts, position, picks_left, late, round_no):
            return player
    return ranked[0]


def draft_league(board: SeasonBoard, strategy_slot: int, rng: numpy.random.Generator) -> list[list[int]]:
    noisy = board.adp + rng.normal(0.0, numpy.maximum(board.stdev, 1.0) * NOISE)
    available = list(range(len(board.adp)))
    rosters: list[list[int]] = [[] for _ in range(TEAMS)]
    for pick in range(TEAMS * ROUNDS):
        team = snake_team(pick)
        round_no = pick // TEAMS + 1
        player = choose_player(
            available,
            board,
            rosters[team],
            round_no,
            late=team == strategy_slot,
            noisy=noisy,
        )
        rosters[team].append(player)
        available.remove(player)
    return rosters


def starter_points(roster: list[int], board: SeasonBoard) -> float:
    total = 0.0
    roster_idx = numpy.array(roster, dtype=int)
    season_points = board.points[roster_idx].sum(axis=1)
    for col in range(len(WEEKS)):
        if col == 0:
            order_key = -board.adp[roster_idx]
        else:
            prior = board.points[roster_idx, :col]
            played = ~board.bye[roster_idx, :col]
            games = played.sum(axis=1)
            scored = numpy.where(played, prior, 0.0).sum(axis=1)
            order_key = numpy.divide(scored, games, out=numpy.zeros_like(scored), where=games > 0)
            order_key = order_key + season_points * 0.0
        ranked = list(roster_idx[numpy.argsort(-order_key)])
        week_total = 0.0
        taken = {pos: 0 for pos in STARTERS}
        used = set()
        for player in ranked:
            if board.bye[player, col]:
                continue
            position = str(board.positions[player])
            if taken[position] < STARTERS[position]:
                taken[position] += 1
                used.add(int(player))
                week_total += board.points[player, col]
        flex_pool = [
            player
            for player in ranked
            if int(player) not in used
            and not board.bye[player, col]
            and str(board.positions[player]) in FLEX
        ]
        if flex_pool:
            week_total += board.points[flex_pool[0], col]
        total += week_total
    return total


def first_qb_round(roster: list[int], board: SeasonBoard) -> int | None:
    for round_no, player in enumerate(roster, start=1):
        if board.positions[player] == "QB":
            return round_no
    return None


def score_league(rosters: list[list[int]], board: SeasonBoard, strategy_slot: int) -> dict:
    points = numpy.array([starter_points(roster, board) for roster in rosters], dtype=float)
    order = numpy.argsort(-points)
    playoff = set(int(team) for team in order[:PLAYOFF_TEAMS])
    others = [team for team in range(TEAMS) if team != strategy_slot]
    qb_rounds = [first_qb_round(roster, board) for roster in rosters]
    chalk_qb = [qb_rounds[team] for team in others if qb_rounds[team] is not None]
    strategy_qb = qb_rounds[strategy_slot]
    strategy_name = None
    if strategy_qb is not None:
        strategy_name = str(board.names[rosters[strategy_slot][strategy_qb - 1]])
    return {
        "season": board.season,
        "slot": strategy_slot + 1,
        "strategy_points": float(points[strategy_slot]),
        "league_points": float(points[others].mean()),
        "gap": float(points[strategy_slot] - points[others].mean()),
        "strategy_playoff": int(strategy_slot in playoff),
        "strategy_rank": int(list(order).index(strategy_slot) + 1),
        "strategy_qb_round": strategy_qb,
        "strategy_qb": strategy_name,
        "chalk_qb_round": float(numpy.mean(chalk_qb)) if chalk_qb else None,
        "early_qb_points": float(
            numpy.mean(
                [
                    points[team]
                    for team in others
                    if qb_rounds[team] is not None and qb_rounds[team] <= 4
                ]
            )
        )
        if any(qb_rounds[team] is not None and qb_rounds[team] <= 4 for team in others)
        else None,
        "late_qb_points": float(
            numpy.mean(
                [
                    points[team]
                    for team in others
                    if qb_rounds[team] is not None and qb_rounds[team] >= 8
                ]
            )
        )
        if any(qb_rounds[team] is not None and qb_rounds[team] >= 8 for team in others)
        else None,
    }


def simulate(board: pandas.DataFrame, weeks: pandas.DataFrame, seasons: tuple[int, ...]) -> pandas.DataFrame:
    rng = numpy.random.default_rng(SEED)
    rows = []
    for season in seasons:
        season_board = build_season(board, weeks, season)
        for slot in range(TEAMS):
            for sim in range(SIMS_PER_SLOT):
                rosters = draft_league(season_board, slot, rng)
                row = score_league(rosters, season_board, slot)
                row["sim"] = sim + 1
                rows.append(row)
        print(f"Simulated {season}: {TEAMS * SIMS_PER_SLOT} leagues", flush=True)
    return pandas.DataFrame(rows)


def season_table(leagues: pandas.DataFrame) -> pandas.DataFrame:
    rows = []
    for season, group in leagues.groupby("season"):
        rows.append(
            {
                "season": int(season),
                "leagues": int(len(group)),
                "strategy_points": float(group["strategy_points"].mean()),
                "league_points": float(group["league_points"].mean()),
                "gap": float(group["gap"].mean()),
                "playoff_rate": float(group["strategy_playoff"].mean()),
                "qb_round": float(group["strategy_qb_round"].mean()),
                "chalk_qb_round": float(group["chalk_qb_round"].mean()),
            }
        )
    return pandas.DataFrame(rows).sort_values("season")


def t_test(season_gaps: numpy.ndarray) -> dict:
    n = len(season_gaps)
    mean = float(season_gaps.mean()) if n else 0.0
    if n < 2:
        return {
            "n": n,
            "mean": mean,
            "sd": 0.0,
            "t": 0.0,
            "p": None,
            "low": mean,
            "high": mean,
        }
    result = stats.ttest_1samp(season_gaps, 0.0, alternative="greater")
    sd = float(season_gaps.std(ddof=1))
    se = sd / numpy.sqrt(n)
    interval = stats.t.interval(0.95, n - 1, loc=mean, scale=se)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "t": float(result.statistic),
        "p": float(result.pvalue),
        "low": float(interval[0]),
        "high": float(interval[1]),
    }


def chi_square(playoffs: int, leagues: int) -> dict:
    made = playoffs
    missed = leagues - playoffs
    expected = leagues * (PLAYOFF_TEAMS / TEAMS)
    table = numpy.array([[made, missed], [expected, leagues - expected]], dtype=float)
    # One-sample: observed vs 50% expectation. Use goodness of fit.
    chi = stats.chisquare([made, missed], f_exp=[expected, leagues - expected])
    return {
        "made": int(made),
        "missed": int(missed),
        "leagues": int(leagues),
        "rate": made / leagues if leagues else 0.0,
        "expected_rate": PLAYOFF_TEAMS / TEAMS,
        "chi": float(chi.statistic),
        "p": float(chi.pvalue),
    }


def season_chi(seasons: pandas.DataFrame) -> dict:
    beat = int((seasons["playoff_rate"] > 0.5).sum())
    n = int(len(seasons))
    chi = stats.chisquare([beat, n - beat], f_exp=[n / 2, n / 2]) if n else None
    return {
        "seasons_above": beat,
        "seasons": n,
        "chi": float(chi.statistic) if chi is not None else 0.0,
        "p": float(chi.pvalue) if chi is not None else 1.0,
    }


def naive_early_late(leagues: pandas.DataFrame) -> dict:
    early = leagues["early_qb_points"].dropna()
    late = leagues["late_qb_points"].dropna()
    return {
        "early": float(early.mean()) if not early.empty else None,
        "late": float(late.mean()) if not late.empty else None,
        "early_n": int(early.shape[0]),
        "late_n": int(late.shape[0]),
    }


def summarize(leagues: pandas.DataFrame, seasons: tuple[int, ...]) -> dict:
    cut = leagues.loc[leagues["season"].isin(seasons)].copy()
    table = season_table(cut)
    gaps = table["gap"].to_numpy(dtype=float)
    playoffs = int(cut["strategy_playoff"].sum())
    return {
        "leagues": cut,
        "seasons": table,
        "t": t_test(gaps),
        "chi_league": chi_square(playoffs, len(cut)),
        "chi_season": season_chi(table),
        "naive": naive_early_late(cut),
        "gap": float(cut["gap"].mean()),
        "strategy_points": float(cut["strategy_points"].mean()),
        "league_points": float(cut["league_points"].mean()),
        "playoff_rate": float(cut["strategy_playoff"].mean()),
        "qb_round": float(cut["strategy_qb_round"].mean()),
        "chalk_qb_round": float(cut["chalk_qb_round"].mean()),
        "n": int(len(cut)),
    }


def run_study() -> dict:
    if not files_ready():
        raise FileNotFoundError("Draft board is missing. Run cache_draft.py.")
    board = pandas.read_parquet(BOARD_PATH)
    weeks = pandas.read_parquet(WEEKS_PATH)
    seasons = tuple(MAIN_SEASONS) + (HOLD_SEASON,)
    leagues = simulate(board, weeks, seasons)
    main = summarize(leagues, MAIN_SEASONS)
    hold = summarize(leagues, (HOLD_SEASON,))
    return {
        "main": main,
        "hold": hold,
        "rule": {
            "teams": TEAMS,
            "rounds": ROUNDS,
            "late_qb_round": LATE_QB_ROUND,
            "weeks": list(WEEKS),
            "playoff_teams": PLAYOFF_TEAMS,
            "sims_per_slot": SIMS_PER_SLOT,
            "main_seasons": list(MAIN_SEASONS),
            "hold_season": HOLD_SEASON,
            "scoring": "PPR",
        },
    }


def publish_draft() -> dict:
    study = run_study()
    published.write(PUBLISHED, VERSION, study)
    main = study["main"]
    hold = study["hold"]
    print(
        f"Main gap {main['gap']:.1f}, t={main['t']['t']:.2f}, p={main['t']['p']:.3f}, "
        f"playoff {main['playoff_rate']:.3f}"
    )
    print(
        f"Hold {HOLD_SEASON} gap {hold['gap']:.1f}, playoff {hold['playoff_rate']:.3f}"
    )
    return study


if __name__ == "__main__":
    publish_draft()
