# After the credits

Aashir Javed | MAT 422 | Final project

I watch three or four movies most weeks, so I was curious how quickly a recommender could pick up on someone's taste. If you rate just five movies, can it already give you a better top ten than a list of popular movies? I used MovieLens 1M to try that with 5, 10, and 20 ratings per viewer.

[Read the final paper](report/After_the_Credits_Final_Report.pdf) · [Open the executed notebook](notebooks/after_the_credits.ipynb) · [View the test results](results/test_summary.csv)

[Backup copies of the paper and code package](https://drive.google.com/drive/folders/1ku8e35LUTCn-s8C9UXIY_R6kA3-vobXt)

## What I found

The popularity list came out ahead all three times. I scored each top ten by where it placed movies the viewer later rated four or five stars. Putting one of those movies second earns more credit than putting it ninth. The table shows that score (NDCG@10), averaged over the same 793 viewers.

| Revealed ratings | Popularity | Genre | Factorization | Selected hybrid |
|---:|---:|---:|---:|---:|
| 5 | 0.32614 | 0.07103 | 0.20338 | 0.20338 |
| 10 | 0.32614 | 0.07399 | 0.22224 | 0.22224 |
| 20 | 0.32614 | 0.07355 | 0.25087 | 0.25087 |

I expected adding genres to help most at five ratings. Instead, validation gave genre similarity zero weight, which is why the last two columns match. I also expected factorization to beat popularity by twenty ratings. It got closer as it saw more ratings, but popularity still led by 0.07527 points. The paired 95% bootstrap interval for that lead was 0.06009 to 0.09081, before any adjustment for multiple comparisons.

## Running it yourself

I used Python 3.13.7. To repeat the experiment, download the repository or unzip the backup package. Open a terminal in the folder containing `run_experiment.py` and create a virtual environment.

```text
python -m venv .venv
```

Activate it on Windows with `.venv\Scripts\activate`, or on macOS/Linux with `source .venv/bin/activate`, then run the commands below.

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiment.py --stage validate --out .qa/reproduction
python run_experiment.py --stage test --out .qa/reproduction
python scripts/make_diagnostics.py --results .qa/reproduction
```

The first run downloads MovieLens 1M from GroupLens and fits nine models. That took several minutes on my machine. The commands above write to `.qa/reproduction`. If you run the experiment again, use a fresh output folder so you can compare the two runs. The original tables are in `results/`, and [the saved settings](results/frozen_choices.json) include the software versions and code fingerprint. Small numerical differences are possible on another machine.

You can also open the [notebook](notebooks/after_the_credits.ipynb) in Jupyter, select the environment you just created, and run the cells in order. It checks that the data, code, model settings, and saved results belong to the same run. On a fresh checkout it rebuilds missing models under `.qa/notebook_run`. There’s a fictional five-movie profile near the end you can edit to see how the recommendations change.

## How I compared the recommendations

I used seed 422 to split the viewers into three groups. Ratings from 4,228 people determined which 3,672 movies made the catalog and how the models scored them. I set aside 906 other viewers for choosing the settings and 906 for the final test. To be included in the comparison, a viewer needed at least 30 ratings in the catalog and at least one later movie they rated four or five stars.

For each viewer, I started with their earliest 20 catalog ratings and revealed the first 5, 10, or 20. I kept all 20 of those movies out of the recommendations every time. That left the same 3,652 movies to rank at each step. It also kept the target movies fixed, so I could see what changed when the model learned a little more about the same person.

I chose the number of factors, regularization strength, and hybrid weight on validation users before scoring the test group. Alongside NDCG@10, I saved Recall@10 and catalog coverage. Recall tells me how many of a viewer’s later favorites made the list. Coverage tells me how much of the catalog appeared across everyone’s lists.

One limit matters when reading the results. MovieLens only records movies people chose to rate. A recommendation could be a good fit and still earn no credit if that viewer never rated it. The [study protocol](docs/study_protocol.md) explains how I handled those missing judgments and what the user split can tell us.

## Files

| Location | Purpose |
|---|---|
| `src/` | Data, models, metrics, and bootstrap |
| `run_experiment.py` | Validation and test stages |
| `notebooks/` | Executed walkthrough and editable example |
| `tests/` | Thirteen numerical and protocol checks |
| `results/` | Frozen choices, complete validation grid, test tables, figures |
| `scripts/make_diagnostics.py` | Descriptive plots and statistics |
| `report/` | Final paper and editable source text |
| `scripts/build_report.py` | PDF builder using recorded results |
| `docs/` | Protocol, requirements, and verification |
| `prompts/` | Assistance and correction record |
| `proposal/` | Submitted plan preserved unchanged |

I included my original two-page proposal after the 22-page paper so you can compare what I expected with what actually happened.

To rebuild the PDF from the saved results, run `python -m pip install -r requirements-report.txt` and then `python scripts/build_report.py`. If you change the experiment, review the written discussion and the layout of the new PDF too.

## Data

I used the [MovieLens 1M release from GroupLens](https://grouplens.org/datasets/movielens/1m/). The loader downloads the official archive when you run the project. GroupLens provides the [dataset description and terms of use](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt).

For the history of the dataset, see F. Maxwell Harper and Joseph A. Konstan’s 2015 paper, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
