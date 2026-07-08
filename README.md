# Premier League Match Prediction (End-to-End: Scraping → Modelling)

An end-to-end project that collects English Premier League match data by web scraping, then trains a machine-learning model to predict match outcomes from it. This started as a Dataquest guided project; I worked through it to understand a full data pipeline — from raw web pages to a validated model.

The repo has two parts, run in order:

1. **`scraping.ipynb`** — collects the data.
2. **`prediction.ipynb`** — builds and evaluates the model on that data.

## Part 1 — Data collection (scraping)

- Scrapes Premier League fixtures and shooting statistics from fbref.com across multiple seasons.
- For each team, pulls two separate tables (Scores & Fixtures and Shooting) and merges them by date.
- Follows the "previous season" links to gather several seasons, pacing requests to scrape respectfully.
- Produces a single match-level dataset (`matches.csv`) of ~1,389 matches with 27 fields.

The real skill in this part is handling messy real web data: multi-level table headers, link filtering, and reliable multi-page crawling.

## Part 2 — Match prediction (modelling)

- Defines the target as whether a team wins a given match.
- Encodes categorical inputs (venue, opponent, kickoff hour, day of week) and trains a Random Forest classifier.
- Adds **rolling-form features** — each team's average goals, shots, shots-on-target, etc. over its previous three matches — so the model reflects recent form rather than just fixed attributes.
- Evaluates with a time-based split (train on earlier dates, test on later) to avoid using future information.

### Results

Precision (of predicted wins, how many were actually wins) is the metric of interest:

| Model | Precision |
|-------|-----------|
| Base features only (venue, opponent, time, day) | ~0.47 |
| + rolling-form features (last 3 matches) | ~0.63 |

Adding recent-form features is what makes the model useful — precision jumps from below a coin flip to ~63%. As a final step, looking only at matches where both teams' models agree (one predicted to win, the other to lose) raises accuracy further: of those agreed cases, the predicted winner was correct about 68% of the time (27 of 40).

## What this project is really about

The value is the **complete pipeline**: raw HTML → clean dataset → engineered features → a model evaluated honestly on future data. The single biggest lesson is that feature engineering (recent form) mattered far more than the choice of model — which is usually true in practice.

## Tech stack

Python, requests, BeautifulSoup, pandas, scikit-learn (RandomForestClassifier).

## How to run

1. Install dependencies:
   ```
   pip install requests beautifulsoup4 pandas scikit-learn lxml
   ```
2. Run **`scraping.ipynb`** first — it produces `matches.csv`.
3. Then run **`prediction.ipynb`**, which reads `matches.csv` and trains the model.

## Notes

- Match data is scraped from fbref.com and belongs to its source, so it isn't stored in the repo — regenerate it by running the scraper.
- Site structure can change over time, which may require small updates to the scraping selectors.
