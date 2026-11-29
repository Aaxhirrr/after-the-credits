# After the credits

**Movie recommendations with limited rating history**

Aashir Javed | MAT 422 | Final project

How much can a recommendation system learn from 5, 10, or 20 ratings? This project compares popularity, genre similarity, regularized matrix factorization, and a weighted hybrid on MovieLens 1M.

[Read the final paper](report/After_the_Credits_Final_Report.pdf) · [Open the executed notebook](notebooks/after_the_credits.ipynb) · [View the test results](results/test_summary.csv)

[Backup copies of the paper and code package](https://drive.google.com/drive/folders/1ku8e35LUTCn-s8C9UXIY_R6kA3-vobXt)

## What happened

Popularity had the highest mean NDCG@10 at all three history sizes. Factorization improved with more ratings, but did not catch up at twenty. Validation selected a hybrid weight of one, so the selected hybrid was identical to factorization.

| Revealed ratings | Popularity | Genre | Factorization | Selected hybrid |
|---:|---:|---:|---:|---:|
| 5 | 0.32614 | 0.07103 | 0.20338 | 0.20338 |
| 10 | 0.32614 | 0.07399 | 0.22224 | 0.22224 |
| 20 | 0.32614 | 0.07354 | 0.25087 | 0.25087 |

These are mean NDCG@10 values for the same 793 test users. At twenty ratings, factorization minus popularity was -0.07527, with an unadjusted paired 95% bootstrap interval of [-0.09081, -0.06009]. Both original hypotheses were unsupported. The paper explains that result and the limits of the offline comparison.

## Run it

Use Python 3.13.7 to match the recorded run. Download this branch or the supplied source package, open a terminal in its root folder, and create an environment:

```text
python -m venv .venv
```

Activate it on Windows with `.venv\Scripts\activate`, or on macOS/Linux with `source .venv/bin/activate`, then run:

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiment.py --stage validate --out .qa/reproduction
python run_experiment.py --stage test --out .qa/reproduction
python scripts/make_diagnostics.py --results .qa/reproduction
```

The first run downloads MovieLens 1M from GroupLens. Internet access is needed for that download and package installation. The grid fits nine models and took several minutes on the development machine. Model files stay local. These commands preserve the paper results under `results/`.

Open `notebooks/after_the_credits.ipynb` in Jupyter or an editor with notebook support and choose the environment containing these packages. Run the cells in order. The notebook verifies source, data, settings, model hashes, and test provenance. A fresh download rebuilds missing models under `.qa/notebook_run`, preserving the recorded results. The editable five-movie example is fictional, not a claim about my personal ratings.

Use a new output folder for a new experiment. Validation refuses to overwrite a completed test run. Floating-point values can vary with platform and numerical libraries; the recorded versions and source fingerprint are in `results/frozen_choices.json`.

## Experiment

- Seed 422 assigns 4,228 users to background training and 906 each to validation and test.
- Background data determine the 3,672-movie catalog and learned movie parameters.
- Eligible evaluation users need at least thirty catalog ratings and a held-out positive.
- The earliest twenty ratings form a pool. Models see the first 5, 10, or 20; all twenty pool movies stay excluded from candidates at every budget.
- Later four- and five-star ratings are positive targets. All 3,652 eligible movies are ranked.
- Validation selects factors, regularization, and blend weights before final test scoring.
- Saved outputs include NDCG@10, Recall@10, coverage, cohort counts, objectives, and paired comparisons.

This simulates limited information about established users. It does not model one historical deployment date. Unrated movies are unjudged rather than known dislikes, and coverage is not a fairness measure. See the [protocol](docs/study_protocol.md).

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

The final PDF has 22 pages, including the workflow discussion and references, followed by the two-page original proposal. Its disclosure is carried forward unchanged. The appendix's expected-results discussion belongs to the proposal stage.

To rebuild the paper, install `requirements-report.txt` and run `python scripts/build_report.py`. The source text discusses the recorded experiment and needs review before using different results. Rebuilt documents still need visual layout checks.

## Data

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) is supplied by GroupLens. See the [official README and terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). Raw data are excluded from this repository and the submission package; the loader downloads the official archive.

Dataset acknowledgment: F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). The paper includes linked modeling and evaluation references.

## Submission access

The [MAT 422 student guide](https://github.com/DynamicLLM/MAT422/blob/main/Projects/README_student_guide.md) asks for the GitHub repository URL in Canvas. The [final project branch](https://github.com/Aaxhirrr/after-the-credits/tree/AASHIR/final-project) contains the paper, executed notebook, code, and results. While this repository is private, the grader needs access to open it.
