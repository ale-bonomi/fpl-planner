# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: a local page served by the existing Python package. One command opens it in the browser. No new framework. The planner stays the engine. Logging (roles, concession sides, snapshots) stays on the command line.

## Users

The person who runs this planner for their own Fantasy Premier League team. They open it around the deadline to decide the team sheet, then close it.

## Product Purpose

Turn a team ID into this week's decisions: who starts, who is captain and vice-captain, which transfers are worth watching, and who is injured or due back. Success is setting the team sheet without reading a terminal dump.

## Positioning

The page reads the squad you already own. It does not assume recommended transfers have been made. Expected points, the legal XI, and captaincy come from this planner's model. Injury text, playing chance, and return dates come from the official FPL feed, parsed the same way the projections already parse them.

## Operating Context

Local machine. The team ID is the number in the Fantasy Premier League Points URL. The solve and history download can take a minute. Re-run when the team or the gameweek changes. Later weeks in the optimizer are not this screen.

## Capabilities and Constraints

- Input is a team ID. Optional offline snapshot, the same as the CLI.
- Show this gameweek's starting XI, bench order, formation, captain, and vice-captain for the current 15.
- Transfers are a watchlist from the existing short-horizon plan. They are not applied to the lineup.
- Injuries and return dates come from FPL `status`, `chance_of_playing_next_round`, and `news`. The return-date parser already in projections is the source.
- Do not rebuild the optimizer, projections, or a transfer market.
- Do not move concession logging, role entry, or snapshots into the page.

## Brand Commitments

The week page is the category standard, played straight beside the official Fantasy Premier League site: a plum header, a green pitch, and white player cards.

## Evidence on Hand

Live FPL bootstrap, fixtures, entry picks, and element summaries, via `fplplanner.api`. Synthetic snapshot under `tests/synthetic.py` for offline checks. No screenshots, logos, or brand assets.

## Product Principles

- This week is the decision. Later weeks stay off this page unless a transfer watchlist needs one line of context.
- The lineup is the squad you own now.
- Show the FPL news the model used, including the date it parsed, and leave unknown returns labeled unknown.
- The command line remains the place to record data and to run research.
