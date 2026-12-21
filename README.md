# Analytics

The app opens on a subject index: baseball, basketball, football, and energy. Open a subject to see the projects inside it. Baseball holds a draft of the expected-contact model, fit on one season of balls in play and scored on the next. Basketball asks whether a back-to-back costs a team its shot, then follows that question into a few clubs and a few players. Football holds the penalties page, which walks regular-season flags from 1999 through the season still being played, and a draft page that asks whether waiting on a quarterback beats a league that follows ADP. Energy asks whether a state called green has switched off coal, oil, and natural gas.

## Open it

From this folder:

```
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The index is at http://localhost:8501. The penalties page is at http://localhost:8501/nfl-penalties, and linked from Football. The draft page is at http://localhost:8501/draft-wait, and linked from Football. The contact draft is at http://localhost:8501/expected-contact, and linked from Baseball. The efficiency page is at http://localhost:8501/nba-logs, and linked from Basketball. On the penalties page, the story uses every regular season. One chart lower on the page, Try a slice, redraws that chart, the game table, and the team ranking. The note under the team chart is saved in `notes.json` when you click Save note.

## Add a project

In `app.py`, add an entry to that subject's list in `CATALOG`. It needs a title, a one-line description, a `url_path`, and a `render` function for the full page. The index lists it on the next reload.

Edit `app.py` to change colors, chart layout, or the counting text. Streamlit reloads the page when you save the file.

## Refresh the data

Opening the page during the season (September through February) checks the most recent Tuesday. If this week's file is not in yet, it downloads only the current season and adds that week's games. Older seasons stay put.

The same check from the command line. The download library pins an old pandas, so install it with dependencies turned off:

```
.\.venv\Scripts\python.exe -m pip install -r requirements-nfl.txt
.\.venv\Scripts\python.exe cache_nfl_data.py --week
```

A full rebuild, every season:

```
.\.venv\Scripts\python.exe cache_nfl_data.py
.\.venv\Scripts\python.exe penalties.py
```

## Baseball

Whose contact was better reads cached regular-season balls in play. The draft file is the 2024 and 2025 seasons. A gradient boosting model learns the wOBA weight of a ball from exit velocity and launch angle, then scores the later season against the results and against Baseball Savant's expected value on the same balls.

pybaseball and scikit-learn are in `requirements.txt`. Rebuild the file with:

```
.\.venv\Scripts\python.exe cache_statcast.py
```

The page is at http://localhost:8501/expected-contact. Month files sit in `data/baseball/parts`. The balls sit in `data/baseball/statcast_bip.parquet`. The live page reads the saved fit in `data/baseball/published/contact.pkl` and does not fit the model when someone opens it. `cache_statcast.py` rewrites the balls and then saves that fit.

## Basketball

The basketball page asks whether a back-to-back costs efficiency. The shot moves about a point. The win rate moves several points. Held against a rested opponent, that shot gap is still about half a point and the win rate is still several points lower, mostly because the other club scores more. The same win-rate drop shows up on a home stand, with no flight in between, and it is steeper on the night a club leaves home. Position moves by less than a point at guard, forward, and center. At home, a rested visitor against a tired home club is the matchup that moves the win rate. When both clubs played yesterday, the home win rate looks like any other home night. A hot and cold switch flips the eight clubs, and another flips the eight players, without reloading the page. A short close, The verdict, sits under the player chart. On localhost, each paragraph has an Edit button that saves into the story file. The live site shows that saved text and does not show the button. A back-to-back is a game on the day after that club's previous game. For a player, a second night means he himself played the day before. True shooting pools every shot in the group. The first game of a season stays out of the rest charts. The log has no injury report and no miles between cities.

The cache starts at 2021-22. Regular season only. A season with fewer than 400 team-games stays on disk and out of the pools. Shot-zone files stay season totals, so they are not part of this story.

```
.\.venv\Scripts\python.exe cache_nba_data.py
```

One season, or a fresh pull of the current season:

```
.\.venv\Scripts\python.exe cache_nba_data.py --seasons 2024-25
.\.venv\Scripts\python.exe cache_nba_data.py --refresh
```

The page is at http://localhost:8501/nba-logs. The league charts use every club.

## Energy

The energy page asks whether a state called green has switched off coal, oil, and natural gas. A renewable ranking and a low-carbon ranking name different states. South Dakota and Iowa lead the renewable share, and a lot of that share is biofuel plus wind. Washington is high because of hydro that was already there in 2005. California is light on energy per person and ninth on the renewable share. Fossil fuels are still most of the fuel in every state the page names, including the leader of the renewable list. The page ends by laying the change since 2015 forward nine years, pulled halfway toward a typical state.

The file is the Energy Information Administration's State Energy Data System, final 2024, released June 26, 2026. A share is that fuel divided by the coal, natural gas, petroleum, nuclear, and renewable fuel burned in the state. Four measurements go into the picture: renewable share, coal share, energy per person, and energy per dollar of real GDP. Each is scaled by its own spread. A principal component fit then collapses them. One combination is the weight of the economy. The other is mostly the renewable share. The page draws the renewable share itself on the vertical axis, so a heavy state with almost no renewable fuel stays at the bottom.

The page is at http://localhost:8501/energy-states. It reads the saved picture in `data/energy/published/energy.pkl` and does not fit again on open. The three source files sit in `data/energy`. To pull them again:

```
.\.venv\Scripts\python.exe cache_energy.py
```

## Tables

`penalties.py` writes:

- `data/tables/games.parquet`: one row per team per game
- `data/tables/penalties.parquet`: one row per flagged play

The dashboard reads those files and aggregates them for the current filters.

## The fit

`analysis.py` asks whether the regular-season rate changed at three pre-chosen officiating seasons: 2004 (defensive holding and illegal contact), 2018 (roughing the passer), and 2021 (taunting). The outcome is flags per team-game, including games with zero. The mean is a yearly drift plus a level shift at each of those seasons. Standard errors are clustered by season. The page reads that fit from `data/tables/published/nfl.pkl`. Opening the page does not fit it again. Building the tables writes the file. The page walks the waves on the chart: the 1999-2003 baseline, the 2004 illegal-contact crackdown, the quiet years from 2006 to 2013, the 2014-2019 holding plateau, 2018 roughing the passer, the 2020 empty-stadium drop, and the 2024 illegal-formation emphasis. Lines on the chart are points of emphasis or rule changes, plus 2020 for the season played without crowds. The era table uses those same stretches. It then shows which calls rose or fell, regular season against the playoffs, and one penalty type as calls per season.

Try a slice filters the team lookup. Those controls do not change the fit.

## Flags in the game

The top of the page is that timeline, in flags per game. Hover a point for the penalty yards in the same season. Each game is the home club's flags plus the away club's flags. The era table walks 1999-03, 2004-05, 2006-13, 2014-19, 2020-23, and 2024-25. The playoff chart draws regular season and playoffs as separate lines. 2026 is the season still being played. One call over time counts that penalty across the regular season, not as a fraction of a game.

The game table lists every game in the Try a slice controls, with each club's flags and yards. Sort it by most flags, fewest flags, or week. Pick a team to keep that club's games. Pick two teams and check "Only games between the picked teams" for the matchup.

Through the year shows week and month. Quarter of the game splits flags into the 1st, 2nd, 3rd, 4th, and overtime.

Heavy clubs against each other ranks clubs inside each season, then keeps games where both teams are in that season's top quarter, or both are in the bottom quarter. The history lines stay on the full file.

## Counting

A row in `penalties.parquet` is a play with `penalty = 1`. The penalized team is `penalty_team`. Penalties per team divides that count by games played, including games with zero flags. Flags in the game add both clubs. Offense means `penalty_team` had the ball. Home and away follow the penalized team.

nflverse already uses the current team codes (LV, LAC, LA) on older seasons.

## Waiting on a quarterback

The draft page asks whether one written rule beats a 12-team PPR league that follows ADP. The rule, frozen before the leagues were scored: one team skips quarterback until round 10, then takes the best quarterback left. The other eleven follow Fantasy Football Calculator ADP, with a little noise from each player's usual slide. Starter points from weeks 1 through 14 decide the season. The top 6 make the playoffs. Kickers and defenses stay out.

The main test is 2015 through 2024. 2025 uses the same rule and was not used to pick the round. A t-test asks whether the waiting team's season-average point gap sits above zero. A chi-square asks whether that team made the playoffs more often than half the league. The live page reads `data/draft/published/draft.pkl` and does not simulate again on open.

```
.\.venv\Scripts\python.exe cache_draft.py
```

That script saves the ADP files and the weekly skill scores under `data/draft`, then writes the saved study.
