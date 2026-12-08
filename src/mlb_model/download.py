"""Download raw data from public GitHub mirrors.

* Retrosheet event files, rosters and game logs (Chadwick Bureau mirror)
* Historical MLB opening/closing moneylines, 2011-2021 (SportsBookReview
  archive, as packaged by the FinnedAI/sportsbookreview-scraper project)
* Sportsbook moneylines 2022-2025 from ESPN's odds API (as published in the
  JMerchen/mlb_metrics repository)

Usage:
    python -m mlb_model.download            # all seasons in config
    python -m mlb_model.download 2019 2021  # a season range
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config

POSTSEASON_CODES = [
    "ALWC", "NLWC", "ALW1", "ALW2", "NLW1", "NLW2",
    "ALD1", "ALD2", "NLD1", "NLD2", "ALCS", "NLCS", "WS",
]


def _fetch(url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            dest.write_bytes(resp.read())
        return "ok"
    except urllib.error.HTTPError as err:
        return f"http {err.code}"


def season_files(season: int) -> list[str]:
    """Return the Retrosheet file names needed for one season."""
    team_file = config.RETRO_DIR / str(season) / f"TEAM{season}"
    _fetch(f"{config.RETRO_RAW_BASE}/{season}/TEAM{season}", team_file)
    names = []
    for line in team_file.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 2 or parts[0] in ("ALS", "NLS"):  # skip All-Star squads
            continue
        team, league = parts[0], parts[1]
        names.append(f"{season}{team}.EV{league}")
        names.append(f"{team}{season}.ROS")
    names += [f"{season}{code}.EVE" for code in POSTSEASON_CODES]
    return names


def download_retrosheet(first: int, last: int) -> None:
    jobs = []
    for season in range(first, last + 1):
        # The mirror stores most game logs as GLyyyy.TXT but a few in lower case.
        dest = config.RETRO_DIR / str(season) / f"GL{season}.TXT"
        for name in (f"GL{season}.TXT", f"gl{season}.txt"):
            if _fetch(f"{config.RETRO_RAW_BASE}/{season}/{name}", dest) in ("ok", "cached"):
                break
        for name in season_files(season):
            url = f"{config.RETRO_RAW_BASE}/{season}/{name}"
            jobs.append((url, config.RETRO_DIR / str(season) / name))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda job: _fetch(*job), jobs))
    ok = sum(r in ("ok", "cached") for r in results)
    print(f"Retrosheet: {ok}/{len(jobs)} files available "
          f"(missing postseason rounds are expected for some years)")


def download_odds() -> None:
    status = _fetch(config.ODDS_URL, config.ODDS_DIR / "mlb_archive_10Y.json")
    print(f"Odds archive 2011-2021: {status}")
    for season in config.ESPN_ODDS_SEASONS:
        status = _fetch(config.ESPN_ODDS_URL.format(season=season),
                        config.ODDS_DIR / f"espn_mlb_odds_{season}.parquet")
        print(f"Odds {season}: {status}")


def main(argv: list[str]) -> None:
    first = int(argv[0]) if argv else config.FIRST_SEASON
    last = int(argv[1]) if len(argv) > 1 else config.LAST_SEASON
    download_retrosheet(first, last)
    download_odds()


if __name__ == "__main__":
    main(sys.argv[1:])
