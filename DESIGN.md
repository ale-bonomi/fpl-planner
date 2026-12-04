---
name: fpldevil
description: A plum header, a green pitch, and white player cards for this week's team sheet.
colors:
  plum: "#37003c"
  plum-ink: "#2a1028"
  mint: "#00ff87"
  paper: "#f4eef2"
  card: "#ffffff"
  line: "#e4d5df"
  pitch-top: "#0e6b38"
  pitch-bottom: "#0b5c30"
  out: "#8d2a12"
  doubt: "#8a5a00"
  muted: "#5c3d58"
  header-blush: "#f3d9f6"
  placeholder: "#4e3148"
typography:
  display:
    fontFamily: "system-ui, \"Segoe UI\", sans-serif"
    fontSize: "clamp(32px, 4vw, 48px)"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "system-ui, \"Segoe UI\", sans-serif"
    fontSize: "22px"
    fontWeight: 700
    lineHeight: 1.4
    letterSpacing: "-0.02em"
  title:
    fontFamily: "system-ui, \"Segoe UI\", sans-serif"
    fontSize: "15px"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "-0.02em"
  body:
    fontFamily: "system-ui, \"Segoe UI\", sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.4
  label:
    fontFamily: "system-ui, \"Segoe UI\", sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.3
rounded:
  control: "6px"
  card: "10px"
  pitch: "16px"
  full: "50%"
spacing:
  "4": "4px"
  "8": "8px"
  "12": "12px"
  "16": "16px"
  "22": "22px"
  "28": "28px"
components:
  button-primary:
    backgroundColor: "{colors.mint}"
    textColor: "{colors.plum}"
    rounded: "{rounded.control}"
    padding: "0 16px"
    height: "44px"
  input:
    backgroundColor: "{colors.card}"
    textColor: "{colors.plum}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "44px"
    width: "9.5rem"
  header:
    backgroundColor: "{colors.plum}"
    textColor: "{colors.card}"
    padding: "20px 28px 18px"
  player-card:
    backgroundColor: "{colors.card}"
    textColor: "{colors.plum-ink}"
    rounded: "{rounded.card}"
    padding: "10px 8px 8px"
    width: "108px"
  armband-captain:
    backgroundColor: "{colors.mint}"
    textColor: "{colors.plum}"
    rounded: "{rounded.full}"
    size: "20px"
  armband-vice:
    backgroundColor: "{colors.card}"
    textColor: "{colors.plum}"
    rounded: "{rounded.full}"
    size: "20px"
  pitch:
    backgroundColor: "linear-gradient(#0e6b38, #0b5c30)"
    rounded: "{rounded.pitch}"
    padding: "22px 12px 0"
  transfer-row:
    textColor: "{colors.plum-ink}"
    padding: "12px 0"
  injury-row:
    textColor: "{colors.plum-ink}"
    padding: "12px 0"
---

> **Status (Dec 2026): "war room" theme.** The plum and mint spec below copied the official Fantasy Premier League look and is retired. The page now uses the war-room theme Alex picked (the Ember Room palette): a near-black plum ground, ember red for action and threat, acid green for gains, glowing rounded cards, Space Grotesk headings, Inter body and JetBrains Mono for numbers. Every colour, font and radius is a token at the top of `fpldevil/static/index.html`:
>
> | token | value | role |
> | --- | --- | --- |
> | `--bg` / `--surface` / `--surface-2` | #0c0a0f / #16121b / #1c1722 | page, panels, raised items |
> | `--border` | #2b2433 | rules and card borders |
> | `--text` / `--text-muted` / `--ink-strong` | #f2edf5 / #a99db4 / #f2edf5 | body, secondary, emphasis |
> | `--brand` / `--on-brand` / `--on-brand-muted` | #120e16 / #f2edf5 / #a194ad | header band |
> | `--accent` / `--accent-soft` / `--on-accent` | #ff5a3c / #ff7a5f / #1a0905 | captain, primary button, focus, selected tab |
> | `--gain` / `--threat` / `--glow` | #9be15d / #ff5a3c / ember 35% | gains, rivals ahead, hover glow |
> | `--pitch-top` / `--pitch-bottom` / `--pitch-line` / `--on-pitch` | #15211a / #0f1813 / #22352a / #cfe9d6 | the pitch |
> | `--status-out` / `--status-doubt` | #ff4d6d / #f5b13d | injured, doubtful |
> | `--font-body` / `--font-display` / `--font-mono` | Inter / Space Grotesk / JetBrains Mono | type |
> | `--radius-card` / `--radius-item` / `--radius-control` | 18 / 12 / 10 px | corners |
>
> The page's content and layout are unchanged. Read "plum" below as `--brand` and "mint" as `--accent`.


# Design System: fpldevil

## Overview

**Creative North Star: "The Category Pitch"**

The page uses the official Fantasy Premier League materials as a working team sheet. A plum bar carries the team name. A green pitch holds the eleven in formation rows, with the bench on a darker strip along the bottom. White cards carry each player. The page around the pitch is blush paper.

The type is the system face at two weights, 400 and 700. The team name is heavy and tightly tracked. Expected points, prices, and the formation line use tabular figures. Mint is scarce: it fills the primary button, the captain's disc, the text selection, and the focus outline. The vice-captain is a white disc with a plum ring.

Depth is limited to two shadows. The pitch lifts off the paper, and the cards lift off the grass. The header and the side lists stay flat, and the lists separate with a hairline. The sheet has no photographs and no illustrated marks. The page is light (`color-scheme: light`).

**Key Characteristics:**
- Plum header, blush-paper page, green pitch, white cards
- Mint on the primary button, the captain mark, text selection, and the focus outline
- system-ui at 400 and 700, with tight tracking on the team name
- Formation rows on the pitch and a darker bench strip along the touchline
- One pitch shadow and one card shadow, with flat lists split by a hairline

## Colors

The palette is the category sheet: plum, pitch green, white cards, and blush paper. Mint is the action. The page is light.

### Primary
- **Club Plum** (#37003c): The header bar. Text on the mint button and the captain disc. Text and caret in the team ID field. Gain figures in the transfer list. Text selection uses plum on mint.

### Secondary
- **Pitch Green** (#0e6b38): Top stop of the pitch.
- **Deep Pitch** (#0b5c30): Bottom stop of the pitch. The sheet background is a vertical gradient from Pitch Green to Deep Pitch.

### Tertiary
- **Action Mint** (#00ff87): The primary button, the captain disc, the text-selection background, and the focus outline.

### Neutral
- **Blush Paper** (#f4eef2): The page background.
- **Card White** (#ffffff): Player cards, the team ID field, the vice disc, and the header title.
- **Plum Ink** (#2a1028): Default text.
- **Muted Plum** (#5c3d58): Fixture lines, section ledes, news lines, and the formation line.
- **Divider Line** (#e4d5df): The top border of transfer rows and injury rows.
- **Header Blush** (#f3d9f6): The gameweek line on the plum bar.
- **Placeholder Ink** (#4e3148): Placeholder text in the team ID field.
- **Unavailable** (#8d2a12): The name and flag of a player who is out, and the return line in the injury list.
- **Doubt** (#8a5a00): Playing-chance flags on cards, and doubt lines in the injury list.

### Named Rules
**The Mint Rule.** Mint fills the primary button, the captain's disc, the text selection, and the focus outline. It does not fill panels, links, or status text. The vice-captain is a white disc with a plum ring.

**The Plum and Pitch Rule.** The header is solid plum. The team sheet is a vertical gradient from pitch green to deep pitch. The surrounding page is blush paper. Those three surfaces keep their roles.

## Typography

**Display Font:** system-ui (with Segoe UI, sans-serif)
**Body Font:** system-ui (with Segoe UI, sans-serif)
**Label/Mono Font:** The same stack. There is no mono face.

**Character:** One system face. Large sizes are bold and slightly tight. Small sizes stay regular, except the button, the flags, and the bench slot.

### Hierarchy
- **Display** (700, clamp(32px, 4vw, 48px), line-height 1.3, tracking -0.03em): The team name in the header.
- **Headline** (700, 22px, line-height 1.4, tracking -0.02em): Section titles. The empty-pitch prompt uses this size and weight, in white. The stylesheet does not set the heading weight; it renders at the browser's bold. The points figure on a card is 22px, weight 700, line-height 1.3, tracking -0.03em, with tabular figures.
- **Title** (700, 15px, line-height 1.3, tracking -0.02em): Player names on cards. Names in the side lists are 17px and bold.
- **Body** (400, 16px, line-height 1.4): Page text, the field, and the button label. The button label is weight 700. A loading message on the pitch is 18px and bold, in white.
- **Label** (400, 12px, line-height 1.3): Fixture and minutes lines on a card, in Muted Plum. Flags are 11px and bold. Below 900px, card names drop to 11px, meta and flags to 9px, and the points figure to 16px.

### Named Rules
**The System Face Rule.** Every role uses system-ui, Segoe UI, sans-serif. Weights are 400 and 700. Expected points, prices, and the formation line use tabular numerals.

## Layout

The page is a plum header over a two-column sheet. The header is a row aligned to the bottom, with a 28px gap and padding of 20px 28px 18px. The team ID field and the primary button sit at the end of that bar, 8px apart.

The sheet is `minmax(0, 1fr)` beside `minmax(260px, 340px)`, with a 22px gap and padding of 22px 28px 48px. The pitch is at least 520px tall, with padding 22px 12px 0, 12px between formation rows, and 12px between cards. Starting cards are 108px wide. Bench cards are 96px wide, in a strip with a 10px gap and padding of 10px 8px 12px. The side column stacks its sections 22px apart. Rows in those lists have 12px of vertical padding.

The spacing that actually repeats is 4px inside a card stack, 8px between the field and the button, 12px between players and inside lists, 22px between the pitch and the side column, and 28px of horizontal inset on the header and the sheet.

Below 900px the header stacks, the form stretches to the bar width, and the sheet becomes one column with 16px of padding. Formation rows and the bench stay on one line, and the cards share that line. The side sections follow the pitch.

### Named Rules
**The Sheet Rule.** The pitch takes the remaining width beside a column that stays between 260px and 340px. Below 900px that column drops under the pitch, the header stacks, and each formation row shares one line without wrapping.

## Elevation & Depth

The page is flat paper with two lifts. The pitch carries a plum-tinted shadow. Each player card carries a dark shadow so it sits on the grass. The header has no shadow. Transfer and injury rows have no shadow; a hairline separates them. The vice disc is drawn with an inset plum ring. Focus is a 2px mint outline, 3px outside the control.

### Shadow Vocabulary
- **Pitch** (`box-shadow: 0 14px 28px rgba(55, 0, 60, 0.16)`): The pitch on the paper.
- **Card** (`box-shadow: 0 8px 16px rgba(0, 0, 0, 0.18)`): A player card on the grass.
- **Vice ring** (`box-shadow: inset 0 0 0 2px #37003c`): The vice-captain disc.

### Named Rules
**The Two Shadows Rule.** The pitch carries one plum-tinted shadow. Player cards carry one dark shadow on the grass. The header, the paper, and the side lists stay flat, and lists separate with a hairline.

## Shapes

Controls are lightly rounded. The field and the primary button are 6px, 44px tall, and borderless. Player cards are 10px. The pitch is 16px, clipped so the bench strip squares off at the bottom corners. Captain and vice marks are 20px circles. Pitch markings are a 2px white line at 28% opacity, inset 7% from each side, with a halfway line and no center circle. The bench is a full-width strip of 22% black.

### Named Rules
**The Ordinary Control Rule.** The text field and the primary button share a 6px radius and a 44px height, with no border. Player cards are 10px. The pitch is 16px. Captain and vice marks are circles.

## Components

### Buttons
- **Shape:** Lightly rounded (6px), 44px tall, no border.
- **Primary:** Action Mint fill, Club Plum text, weight 700, padding 0 16px. The label is sentence case, in the body size. The label reads "Show this week", and "Reading the squad…" while the week loads.
- **Hover / Focus:** Hover brightens the fill (`filter: brightness(1.05)`). Focus is the shared 2px mint outline, offset 3px.
- **Disabled:** While the request runs, the button shows a progress cursor and `filter: saturate(0.6)`.

### Cards / Containers
- **Corner Style:** 10px on player cards. 16px on the pitch.
- **Background:** Card White on the player. The pitch gradient on the sheet. A 22% black strip behind the bench.
- **Shadow Strategy:** The card shadow on players. The pitch shadow on the sheet. See Elevation & Depth.
- **Border:** None on the card. Pitch markings are the white lines described in Shapes.
- **Internal Padding:** 10px 8px 8px on a starting card. 8px 2px below 900px. Bench cards are 96px wide on the wide layout.
- **Content:** Centered. A captain or vice disc, then the name, then the club and fixture in Muted Plum, then the expected points in tabular figures. A minutes line uses the label size. A playing-chance flag is 11px, bold, in Doubt. An unavailable player turns the name and the flag to Unavailable.
- **Bench slot:** Bench cards add an 11px bold uppercase line, tracking 0.06em, in Muted Plum, above the name. Starting cards do not.

### Inputs / Fields
- **Style:** Borderless Card White, Club Plum text and caret, 6px radius, 44px tall, padding 0 12px, width 9.5rem. Placeholder Ink at rest. The visible label is clipped; the placeholder reads "Team ID".
- **Focus:** The shared 2px mint outline, offset 3px.
- **Disabled:** The field has no disabled styling. The button carries the loading state.

### Navigation
- **Style:** A solid Club Plum bar. The team name is the display style, in Card White. The gameweek line is 15px Header Blush, 8px under the name. The field and the primary button sit at the trailing end, aligned to the bottom of the bar.
- **Mobile:** Below 900px the bar stacks and the form stretches, with the field taking the remaining width.

### Captain and vice marks
The captain is a 20px Action Mint disc with a bold 12px Club Plum letter. The vice is a 20px Card White disc with a 2px inset Club Plum ring and a Club Plum letter. Both sit centered above the name.

### Pitch
A 16px panel, minimum height 520px, gradient from Pitch Green to Deep Pitch, with the pitch shadow. Formation rows are centered. When the squad arrives, each row settles in over 480ms (`cubic-bezier(0.16, 1, 0.3, 1)`), rising 12px and clearing a 4px blur, staggered 40ms per row. The motion is removed when the user prefers reduced motion. Empty and loading copy sits in white, centered, at headline size (empty) or 18px (status).

### Transfer and injury rows
Flat rows on the paper, 12px of vertical padding, separated by a Divider Line. The player name is 17px and bold. Gain figures are Club Plum and tabular. A points hit is bold Plum Ink. Return lines are bold Unavailable. Doubt lines are bold Doubt. News is Muted Plum.

## Do's and Don'ts

### Do:
- **Do** use Club Plum for the header bar and for text on mint and on the white field.
- **Do** paint the team sheet with the vertical pitch gradient and put each player on a white card.
- **Do** keep mint to the primary button, the captain mark, text selection, and the focus outline.
- **Do** mark the vice-captain with a white disc and a plum ring.
- **Do** set every role in system-ui, Segoe UI, sans-serif.
- **Do** use tabular figures for expected points, prices, and the formation line.
- **Do** leave the page background flat and let the pitch and the cards carry the shadows.

### Don't:
- **Don't** use mint as a panel fill, a link color, or a status color.
- **Don't** introduce a second typeface, a display face, or a monospace face.
- **Don't** add photographic or illustrated rasters. Players are type on white cards.
- **Don't** lift the header or the side lists. They stay flat, and lists use the hairline.
- **Don't** use a hard offset shadow.
- **Don't** restyle the field or the button into pills or outlined ghosts. They stay 6px, 44px tall, and borderless.
