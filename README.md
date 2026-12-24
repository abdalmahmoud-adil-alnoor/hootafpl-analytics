# HootaFPL Analytics

A Fantasy Premier League analytics project in the style of tools such as HootaFPL. It ranks players, predicts expected points for the next gameweek, recommends captain picks, and selects an optimal fifteen player squad under the real game constraints.

![Optimal squad dashboard preview](optimal-squad-dashboard.png)

## Honest data note

Every player, price and statistic in this project is synthetic. The data is generated in code from a fixed random seed, so anyone can reproduce the exact results below. Team names are used only as familiar labels for a twenty team league structure. No real player data, live feed or official Fantasy Premier League data is used, and the player names are invented combinations. This makes the project safe to share and easy to rerun, while the methods transfer directly to a real data feed.

## Results at a glance

The default run uses seed 42 and simulates 460 players across 20 teams over 20 gameweeks, giving 9,200 player gameweek rows.

| Item | Result |
| --- | --- |
| Best model by held out RMSE | Ridge regression |
| Held out MAE | 1.8479 points |
| Held out RMSE | 2.6781 points |
| Held out R squared | 0.2150 |
| MAE improvement over the train mean baseline | 14.6 percent |
| MAE improvement over the form baseline | 12.2 percent |
| Optimal formation | 3-4-3 |
| Squad cost | 100.0m of a 100.0m budget |
| Starting eleven expected points | 52.72 |
| Captain | Rafael Garcia, 6.02 expected points |
| Total expected points with captain doubled | 58.74 |
| Bench expected points | 14.73 |
| Objective gain over the greedy baseline | 3.324 points |

## How to run

You need Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Useful options:

```bash
python main.py --seed 7
python main.py --budget 95
python main.py --no-charts
python -m pytest -q
```

A normal run takes well under a minute. It prints the model comparison, the top ten ranked players, five captain picks and the full optimal squad. It also writes the files listed under Outputs below and regenerates all four charts.

## What the project does

### 1. Synthetic player and gameweek data

Each of the 20 teams has 23 players: 3 goalkeepers, 8 defenders, 8 midfielders and 4 forwards. Every player has a latent ability rating, a price inside a position price band, a realistic place in the depth chart, and team attack and defence strengths. A second choice goalkeeper almost never plays, while the fifth defender or midfielder rotates in, which keeps minutes realistic.

Twenty gameweeks are then simulated match by match. Minutes, goals, assists, clean sheets, saves and bonus points follow position based scoring rules close to the real game. Expected goals and expected assists are generated before the actual goals and assists are drawn, so a player can overperform or underperform his underlying numbers, just as in real football. Fixture difficulty runs from 1 for the easiest match to 5 for the hardest and reflects opponent strength and home advantage.

The aggregated snapshot for each player includes total points, form over the last five gameweeks, minutes, goals, assists, clean sheets, saves, bonus, expected goals, expected assists, expected goal involvement, points per million, points per 90 minutes, an ICT style index, ownership percentage, and fixture difficulty for the next match and the next five matches.

### 2. Expected points prediction

The prediction task is to estimate a player points total before a gameweek starts. Features known before the match are price, position, form over the previous three gameweeks, minutes over the previous three gameweeks, expected goal involvement over the previous three gameweeks, points scored so far, fixture difficulty, home or away, team attack and defence strength, opponent attack and defence strength, and the chance of starting. Rolling features use only earlier gameweeks, so there is no look ahead leakage.

Models train on gameweeks 1 to 15, which is 6,900 rows, and are tested on gameweeks 16 to 20, which is 2,300 rows. A time based split is used instead of a random split because that matches how the tool would be used in a real season. Three scikit-learn models are compared with two simple baselines. The winning model is chosen by RMSE rather than MAE, because badly missing the occasional haul is costly for captaincy decisions even when the typical error looks slightly better.

| Model | MAE | RMSE | R squared |
| --- | ---: | ---: | ---: |
| Ridge regression | 1.8479 | 2.6781 | 0.2150 |
| Random forest | 1.8776 | 2.7063 | 0.1984 |
| Gradient boosting | 1.8458 | 2.7868 | 0.1500 |
| Train mean baseline | 2.1638 | 3.0235 | -0.0006 |
| Form baseline | 2.1055 | 3.0993 | -0.0513 |

Gradient boosting has the lowest MAE by a small margin, but Ridge regression wins on RMSE and R squared, so Ridge regression produces the expected points used for ranking and squad selection. An R squared near 0.21 is a realistic result for single gameweek points, where one goal or one clean sheet swings the total. The chart below shows the usual compression of predictions: the model rarely predicts a haul, and most large actual scores were only partly predictable before the match.

### 3. Player ranking and value

Value is expected points divided by price, read as expected points per 1.0m spent. The composite ranking blends percentile scores taken within each position, so cheap goalkeepers do not crowd every attacker out of the list on value alone. The weights are 50 percent expected points, 30 percent value, 10 percent form and 10 percent the next five fixture run. A five week expected points view is also produced by adjusting the next gameweek estimate for fixture difficulty.

Top ten by composite score in the default run:

| Rank | Player | Team | Position | Price | Expected points | Value | Composite |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Lucas Tanaka | Southampton | DEF | 5.3m | 4.459 | 0.8413 | 95.39 |
| 2 | Ivan Urban | Man City | GK | 4.2m | 3.458 | 0.8233 | 95.14 |
| 3 | Hugo Almeida | Everton | DEF | 4.3m | 4.163 | 0.9681 | 94.75 |
| 4 | Marco Baker | Man City | FWD | 7.1m | 5.057 | 0.7123 | 94.68 |
| 5 | Omar Hall | Everton | GK | 5.0m | 3.952 | 0.7904 | 94.25 |
| 6 | Samuel Moore | Everton | MID | 6.1m | 4.587 | 0.7520 | 94.14 |
| 7 | Carlos Upton | Crystal Palace | GK | 4.8m | 3.539 | 0.7373 | 94.13 |
| 8 | Carlos Clark | Everton | DEF | 4.6m | 4.154 | 0.9030 | 94.07 |
| 9 | Noah Zamora | Man City | MID | 6.7m | 4.526 | 0.6755 | 93.86 |
| 10 | Felix Dubois | Everton | MID | 7.0m | 4.545 | 0.6493 | 93.65 |

### 4. Captain picks

Captain options are ranked by expected points, with the doubled captain score, form, next fixture difficulty, home or away, ownership and a differential score that rewards strong picks owned by fewer managers.

| Player | Team | Position | Price | Expected points | As captain | Form | Fixture difficulty | Ownership |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rafael Garcia | Everton | FWD | 10.9m | 6.017 | 12.03 | 7.2 | 2 | 54.9 percent |
| Ivan Foster | Southampton | MID | 10.9m | 5.352 | 10.70 | 3.2 | 2 | 26.1 percent |
| Marco Baker | Man City | FWD | 7.1m | 5.057 | 10.11 | 3.2 | 2 | 30.4 percent |
| Fabio Vaughn | Everton | MID | 7.5m | 4.966 | 9.93 | 2.0 | 2 | 23.3 percent |
| Carlos Eriksen | Leicester | FWD | 8.7m | 4.958 | 9.92 | 8.8 | 4 | 67.3 percent |

Rafael Garcia is the clear captain pick on expected points and has an easy fixture. Ivan Foster is the stronger differential, with the second best expected points at much lower ownership.

### 5. Optimal squad selection

Squad selection is solved exactly as a mixed integer linear program with SciPy. There are three binary choices for every player: in the squad, in the starting eleven, and captain. The objective maximises starting eleven expected points, plus the captain expected points one extra time because captain points count double, plus one quarter of bench expected points so the solver still buys bench cover with some upside instead of treating the bench as worthless.

Constraints enforced and then verified in code:

- Exactly 15 players: 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards.
- Total price at or below the budget, 100.0m by default.
- At most 3 players from any one team.
- Exactly 11 starters in a legal formation: 1 goalkeeper, 3 to 5 defenders, 2 to 5 midfielders and 1 to 3 forwards.
- Exactly 1 captain, who must be in the starting eleven.
- No duplicate players.

Optimal squad in the default run, formation 3-4-3, cost 100.0m:

| Player | Team | Position | Price | Expected points | Role |
| --- | --- | --- | ---: | ---: | --- |
| Omar Hall | Everton | GK | 5.0m | 3.952 | Starter |
| Lucas Tanaka | Southampton | DEF | 5.3m | 4.459 | Starter |
| Lucas Vidal | Southampton | DEF | 5.0m | 4.369 | Starter |
| Pablo Zielinski | Ipswich | DEF | 6.6m | 4.230 | Starter |
| Ivan Foster | Southampton | MID | 10.9m | 5.352 | Starter |
| Fabio Vaughn | Everton | MID | 7.5m | 4.966 | Starter |
| Theo Jones | Ipswich | MID | 7.8m | 4.836 | Starter |
| Noah Zamora | Man City | MID | 6.7m | 4.526 | Starter |
| Rafael Garcia | Everton | FWD | 10.9m | 6.017 | Starter and captain |
| Marco Baker | Man City | FWD | 7.1m | 5.057 | Starter |
| Carlos Eriksen | Leicester | FWD | 8.7m | 4.958 | Starter |
| Ivan Urban | Man City | GK | 4.2m | 3.458 | Bench |
| Jack Novak | Crystal Palace | DEF | 4.7m | 3.961 | Bench |
| Harry Upton | Crystal Palace | DEF | 4.3m | 3.573 | Bench |
| George Adams | Ipswich | MID | 5.3m | 3.740 | Bench |

The starting eleven totals 52.72 expected points, and 58.74 with the captain doubled. A greedy baseline that simply takes the highest expected points player by player, while reserving enough budget to complete a legal squad, reaches a 4-5-1 formation costing 99.8m with 55.63 expected points including its captain. The exact optimiser beats the greedy objective by 3.324 points, which shows the value of solving the budget, formation and captain choices together instead of one pick at a time.

## Outputs

Running the program writes:

- `data/players.csv` with the full ranked player snapshot.
- `outputs/player-rankings.csv` with the same rankings for analysis.
- `outputs/optimal-squad.csv` with the selected fifteen players.
- `outputs/greedy-squad.csv` with the greedy baseline squad.
- `outputs/captain-picks.csv` with the top five captain options.
- `outputs/summary.json` with metrics, squad checks and headline results.
- Four charts in `assets/`: top players and value, predicted versus actual, the optimal squad dashboard preview, and price against expected points.

## Project structure

```text
main.py                 command line entry point
requirements.txt        Python dependencies
src/hootafpl/data.py    seeded synthetic data generation
src/hootafpl/model.py   expected points models and metrics
src/hootafpl/ranking.py ranking, value and captain picks
src/hootafpl/optimizer.py exact squad optimisation and verification
src/hootafpl/charts.py  chart generation
src/hootafpl/pipeline.py end to end pipeline
tests/                  pytest test suite
assets/                 generated charts
data/                   generated player snapshot
outputs/                generated rankings, squads and summary
```

## Tests

```bash
python -m pytest -q
```

The suite covers the player pool shape and position counts, reproducibility from the seed, price and fixture difficulty ranges, snapshot columns, the time based split, the best model beating both baselines, ranking order and value arithmetic, captain doubling, every squad constraint, the captain being the highest expected points starter, the greedy baseline being legal but no better than the optimum, a tighter 85.0m budget, and the pipeline writing all outputs and charts.

## Limitations and next steps

- The data is synthetic, so the findings describe the simulation, not real players. The same pipeline can accept a real feed with the same columns.
- Single gameweek points are noisy. Expected points should be read as a ranking aid, not a promise.
- The optimiser trusts the model expected points. In real use, injury news, rotation risk and price changes would need a manual review before transfers.
- Natural extensions are a multi gameweek optimiser that plans transfers, a live data connector, and a web dashboard with filters by position, team, price and fixture run.

## Licence

MIT. See the LICENSE file.

## Portfolio

Project page: [HootaFPL Analytics by Abdalmahmoud Adil Alnoor Suliman](https://abdalmahmoud-adil.pages.dev/en/projects/hootafpl-analytics/) · [Arabic project page](https://abdalmahmoud-adil.pages.dev/ar/projects/hootafpl-analytics/) · [Portfolio](https://abdalmahmoud-adil.pages.dev/en/)
