"""Parse Retrosheet event files into tidy game and plate-appearance tables.

Retrosheet event files are line-based. The record types used here:

    id,NYA201903280                         new game (home team + date + game number)
    info,<key>,<value>                      game metadata (date, temperature, ...)
    start,<player>,"<name>",<team>,<bat order>,<field pos>
    sub,  <player>,"<name>",<team>,<bat order>,<field pos>
    play,<inning>,<team>,<batter>,<count>,<pitches>,<event>

`team` is 0 for the visitors and 1 for the home team. Field position 1 is the
pitcher, so `start`/`sub` records with position 1 tell us who is pitching.

The event string is "<basic play>/<modifiers>.<runner advances>", for example
"S9/L89S.2-H;1-3" is a single to right, runner from second scores, runner
from first to third.

Only what the model needs is extracted: who batted, who pitched, the
plate-appearance outcome and the final score (rebuilt from the advances and
checked against the official game logs in the tests).
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import config

# Events that do not end a plate appearance (stolen bases, wild pitches, ...).
NON_PA_PREFIXES = ("NP", "POCS", "PO", "CS", "SB", "WP", "PB", "BK", "DI", "OA", "FLE")
HR_PATTERN = re.compile(r"^H(R)?\d*$")
SCORE_PATTERN = re.compile(r"([B123])([-X])H(\([^)]*\))*")


def classify_event(event: str) -> str | None:
    """Map a Retrosheet event string to a plate-appearance outcome.

    Returns None for events that do not end a plate appearance.
    Outcomes: K, BB, IBB, HBP, 1B, 2B, 3B, HR, ROE, FC, CI, OUT.
    """
    basic = event.split(".")[0].split("/")[0]
    if basic.startswith(NON_PA_PREFIXES):
        return None
    if basic.startswith("K"):
        return "K"
    if basic.startswith("IW") or basic == "I" or basic.startswith("I+"):
        return "IBB"
    if basic.startswith("W"):  # "WP" is caught by NON_PA_PREFIXES above
        return "BB"
    if basic.startswith("HP"):
        return "HBP"
    if HR_PATTERN.match(basic):
        return "HR"
    if basic.startswith("S"):
        return "1B"
    if basic.startswith("D"):  # D7, DGR ("DI" is caught above)
        return "2B"
    if basic.startswith("T"):
        return "3B"
    if basic.startswith("E"):
        return "ROE"
    if basic.startswith("FC"):
        return "FC"
    if basic.startswith("C"):
        return "CI"
    if basic[:1].isdigit():
        return "OUT"
    return "OUT"  # rare malformed records; counted as an out


TAG_PATTERN = re.compile(r"^(UR|NR|RBI|NORBI|TUR|WP|PB|TH\d?|INT|AP|BINT)$")


def _out_overturned_by_error(paren_text: str) -> bool:
    """'3XH(E2)' is a runner who would have been out but scored on an error.

    '1XH(E1)(72)' is different: an error, then a later putout, so he is out.
    The deciding group is the last parenthetical that is a fielding sequence
    rather than a tag such as (UR) or (NR).
    """
    groups = [g for g in re.findall(r"\(([^)]*)\)", paren_text) if not TAG_PATTERN.match(g)]
    return bool(groups) and "E" in groups[-1]


def runs_on_play(event: str, outcome: str | None) -> int:
    """Count runs scored on one play from its runner-advance section."""
    parts = event.split(".", 1)
    basic = parts[0].split("/")[0]
    advances = parts[1] if len(parts) == 2 else ""
    runs = 0
    batter_scored = False
    third_scored = False
    for adv in advances.split(";"):
        adv = adv.strip()
        m = SCORE_PATTERN.match(adv)
        if not m:
            continue
        runner, kind = m.group(1), m.group(2)
        if kind == "X" and not _out_overturned_by_error(adv[m.end(2) + 1:]):
            continue
        runs += 1
        batter_scored |= runner == "B"
        third_scored |= runner == "3"
    if outcome == "HR" and not batter_scored:
        runs += 1
    # A steal of home ("SBH", also "K+SBH") is written without an advance.
    if "SBH" in basic and not third_scored:
        runs += 1
    return runs


def _sac_flags(event: str) -> tuple[bool, bool]:
    modifiers = event.split(".")[0].split("/")[1:]
    return any(m.startswith("SH") for m in modifiers), any(m.startswith("SF") for m in modifiers)


def parse_event_file(path: Path) -> tuple[list[dict], list[dict]]:
    """Parse one event file into (games, plate_appearances) record lists."""
    games: list[dict] = []
    pas: list[dict] = []
    game: dict | None = None
    pitcher = {0: None, 1: None}

    game_type = "regular" if path.suffix.upper() in (".EVA", ".EVN") else "post"
    if path.name.upper().endswith("AS.EVE"):
        return games, pas  # skip All-Star games

    with open(path, encoding="latin-1") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            rec, _, rest = line.partition(",")
            if rec == "id":
                game = {
                    "game_id": rest, "game_type": game_type,
                    "home_sp": None, "away_sp": None,
                    "home_lineup": [None] * 9, "away_lineup": [None] * 9,
                    "home_runs": 0, "away_runs": 0,
                }
                games.append(game)
                pitcher = {0: None, 1: None}
            elif game is None:
                continue
            elif rec == "info":
                key, _, value = rest.partition(",")
                if key in ("visteam", "hometeam", "date", "number", "daynight",
                           "temp", "windspeed", "winddir", "site"):
                    game[key] = value
            elif rec in ("start", "sub"):
                fields = _split_player_record(rest)
                pid, team, order, pos = fields[0], int(fields[2]), int(fields[3]), int(fields[4])
                side = "home" if team == 1 else "away"
                if pos == 1:
                    pitcher[team] = pid
                    if rec == "start":
                        game[f"{side}_sp"] = pid
                if rec == "start" and 1 <= order <= 9:
                    game[f"{side}_lineup"][order - 1] = pid
            elif rec == "play":
                inning, team, batter, _count, _pitches, event = rest.split(",", 5)
                team = int(team)
                outcome = classify_event(event)
                runs = runs_on_play(event, outcome)
                if runs:
                    game["home_runs" if team == 1 else "away_runs"] += runs
                if outcome is None:
                    continue
                fielding = 1 - team
                sh, sf = _sac_flags(event)
                pas.append({
                    "game_id": game["game_id"],
                    "bat_home": team == 1,
                    "batter": batter,
                    "pitcher": pitcher[fielding],
                    "sp_flag": pitcher[fielding] == game["home_sp" if fielding == 1 else "away_sp"],
                    "outcome": outcome,
                    "sh": sh,
                    "sf": sf,
                })
    return games, pas


def _split_player_record(rest: str) -> list[str]:
    """Split 'pid,"Name, Jr.",team,order,pos' respecting the quoted name."""
    pid, _, tail = rest.partition(",")
    if tail.startswith('"'):
        end = tail.index('"', 1)
        name, tail = tail[1:end], tail[end + 2:]
    else:
        name, _, tail = tail.partition(",")
    return [pid, name] + tail.split(",")


def parse_rosters(season_dir: Path) -> pd.DataFrame:
    rows = []
    for ros in sorted(season_dir.glob("*.ROS")):
        for line in ros.read_text(encoding="latin-1").splitlines():
            parts = line.split(",")
            if len(parts) >= 7:
                rows.append({"player_id": parts[0], "name": f"{parts[2]} {parts[1]}",
                             "bats": parts[3], "throws": parts[4], "team": parts[5],
                             "season": int(season_dir.name)})
    return pd.DataFrame(rows).drop_duplicates("player_id")


def parse_game_logs(season_dir: Path, season: int) -> pd.DataFrame:
    """Official final scores from the Retrosheet game log (regular season)."""
    path = season_dir / f"GL{season}.TXT"
    gl = pd.read_csv(path, header=None, usecols=[0, 1, 3, 6, 9, 10], dtype=str)
    gl.columns = ["date", "number", "away", "home", "away_score", "home_score"]
    gl["game_id"] = gl["home"] + gl["date"] + gl["number"]
    return gl[["game_id", "away_score", "home_score"]].astype(
        {"away_score": int, "home_score": int})


def _parse_one(path: Path):
    return parse_event_file(path)


def build_tables(first: int = config.FIRST_SEASON, last: int = config.LAST_SEASON):
    """Parse every season and return (games, pa, rosters) DataFrames."""
    files = []
    for season in range(first, last + 1):
        season_dir = config.RETRO_DIR / str(season)
        files += sorted(season_dir.glob("*.EV[ANE]"))

    games, pas = [], []
    with ProcessPoolExecutor() as pool:
        for g, p in pool.map(_parse_one, files, chunksize=4):
            games += g
            pas += p

    games_df = pd.DataFrame(games)
    games_df["date"] = pd.to_datetime(games_df["date"], format="%Y/%m/%d")
    games_df["season"] = games_df["date"].dt.year
    games_df = games_df.rename(columns={"visteam": "away", "hometeam": "home"})
    for col in ("temp", "windspeed"):
        games_df[col] = pd.to_numeric(games_df[col], errors="coerce")

    # Attach official scores for regular-season games; postseason scores come
    # from the play-by-play reconstruction (validated against game logs).
    logs = pd.concat([parse_game_logs(config.RETRO_DIR / str(s), s)
                      for s in range(first, last + 1)], ignore_index=True)
    games_df = games_df.merge(logs, on="game_id", how="left")
    games_df["home_score"] = games_df["home_score"].fillna(games_df["home_runs"]).astype(int)
    games_df["away_score"] = games_df["away_score"].fillna(games_df["away_runs"]).astype(int)
    games_df["home_win"] = (games_df["home_score"] > games_df["away_score"]).astype(int)

    pa_df = pd.DataFrame(pas)
    pa_df = pa_df.merge(games_df[["game_id", "date", "season", "home", "away"]], on="game_id")
    pa_df["bat_team"] = pa_df["home"].where(pa_df["bat_home"], pa_df["away"])
    pa_df["fld_team"] = pa_df["away"].where(pa_df["bat_home"], pa_df["home"])
    pa_df = pa_df.drop(columns=["home", "away"])

    rosters = pd.concat([parse_rosters(config.RETRO_DIR / str(s))
                         for s in range(first, last + 1)][::-1], ignore_index=True)
    rosters = rosters.drop_duplicates("player_id")  # most recent season wins
    return games_df.sort_values(["date", "game_id"]).reset_index(drop=True), pa_df, rosters
