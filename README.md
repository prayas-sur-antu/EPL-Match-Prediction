# Premier League Match Prediction (Scraping to Modelling)

An end-to-end project that collects English Premier League match data by web scraping, then trains a machine learning model to predict match outcomes. This started as a Dataquest portfolio project, which I worked through to understand a full data pipeline from raw web pages to a validated model.

The repo has two parts, run in order:

1. **`scraping.ipynb`** collects the data.
2. **`prediction.ipynb`** builds and evaluates the model on that data.

## Part 1: Data collection (scraping)

- Scrapes Premier League fixtures and shooting statistics from fbref.com across several seasons.
- For each team, pulls two tables (Scores & Fixtures and Shooting) and merges them by date.
- Follows the "previous season" links to gather several seasons, pausing between requests.
- Produces a single match-level dataset (`matches.csv`) of about 1,389 matches with 27 fields.

The main challenge in this part is messy web data: multi-level table headers, link filtering and reliable crawling across many pages.

## Part 2: Match prediction (modelling)

- Defines the target as whether a team wins a given match.
- Encodes categorical inputs (venue, opponent, kick-off hour and day of week) and trains a random forest classifier.
- Adds **rolling-form features**: each team's average goals, shots, shots on target and other statistics over its previous three matches, so the model reflects recent form rather than only fixed attributes.
- Evaluates with a time-based split (training on earlier dates and testing on later ones) to avoid using future information.

### Results

Precision (of predicted wins, how many were actual wins) is the metric of interest:

| Model | Precision |
|-------|-----------|
| Base features only (venue, opponent, time, day) | ~0.47 |
| With rolling-form features (last 3 matches) | ~0.63 |

Adding recent-form features is what makes the model useful, raising precision from below a coin flip to about 63%. As a final step, looking only at matches where both teams' predictions agree (one predicted to win and the other to lose), the predicted winner was correct in 27 of 40 cases (about 68%). Feature engineering mattered far more here than the choice of model.

## How to run

`prediction.ipynb` runs on the included `matches.csv`; it was last run with pandas 2.3 and scikit-learn 1.x. `scraping.ipynb` needs internet access to fbref.com.

## Tech stack

Python, requests, BeautifulSoup, pandas, scikit-learn (RandomForestClassifier).

## Notes

- The site's structure can change over time, which may require small updates to the scraping selectors.
