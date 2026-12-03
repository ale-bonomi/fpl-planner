"""Time the per-team pages against a gameweek build, as the team API will run them.

    python scripts/time_team.py build [team_id]

With no team ID, the top team of the overall league is used. Prints a Markdown table.
Set FPLDEVIL_OFFLINE to a snapshot directory to run without the network.
"""
from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path

from fpldevil.analytics import build_analytics
from fpldevil.context import TeamClient, load_context
from fpldevil.leagues import build_leagues, entry_leagues
from fpldevil.week import build_week

OVERALL_LEAGUE = 314


def main() -> None:
    build = Path(sys.argv[1])
    rows = []
    t0 = time.perf_counter()
    ctx = load_context(build)
    rows.append(("load build (once per server start)", time.perf_counter() - t0))
    client = TeamClient(build / "snapshot", cache_dir=None, offline_dir=os.environ.get("FPLDEVIL_OFFLINE"))
    if len(sys.argv) > 2 and sys.argv[2]:
        team = int(sys.argv[2])
    else:
        team = int(client.league_standings(OVERALL_LEAGUE)["standings"]["results"][0]["entry"])
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    build_week(client, team, mode="short", time_limit=10, ctx=ctx)
    rows.append(("week page", time.perf_counter() - t0))
    t0 = time.perf_counter()
    private = [row["id"] for row in entry_leagues(client, team) if row["private"]][:1]
    build_leagues(client, team, private or None, ctx=ctx)
    rows.append(("leagues page", time.perf_counter() - t0))
    t0 = time.perf_counter()
    build_analytics(client, team, ctx=ctx)
    rows.append(("analytics page", time.perf_counter() - t0))
    cpu = time.process_time() - cpu0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"### Per-team timing (GW{ctx.gw}, {len(ctx.histories)} histories in the build)\n")
    print("| step | seconds |\n| --- | --- |")
    for name, secs in rows:
        print(f"| {name} | {secs:.1f} |")
    print(f"\nCPU for the three pages: {cpu:.1f} s. Peak memory: {peak:.0f} MB.")


if __name__ == "__main__":
    main()
