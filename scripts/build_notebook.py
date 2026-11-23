"""Write the notebook without changing the experiment or its saved results."""

from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))


md(r"""
# After the credits
### Movie recommendations with limited rating history

**Aashir Javed | MAT 422 | Final project**

I have watched thousands of movies, and I usually see three or four each week with
AMC Stubs A-List. That makes this a question I actually care about: how much does
a recommendation system need to know before its suggestions become useful?

We compare popularity, genre similarity, matrix factorization, and a hybrid after
revealing **5, 10, or 20 ratings from the same users**. The data come from MovieLens
1M. These are established users with most of their history hidden, so the experiment
simulates limited information rather than following genuinely new users.

The notebook follows the calculations and the actual experiment. The
[paper](../report/After_the_Credits_Final_Report.pdf) contains the full discussion.
The submitted [project plan](../proposal/After_the_Credits_Project_Plan.pdf) is
preserved separately, including its original disclosure statement.
""")

md(r"""
## 1. Getting the notebook running

Download this repository, install the packages in `requirements.txt`, and open this
notebook from the repository or its `notebooks` folder. Run the cells in order.
The first data cell downloads MovieLens 1M if it is not already cached locally.

The complete experiment runs through `run_experiment.py`, which is also usable
without Jupyter. On the original environment, the notebook uses verified saved
results when their models are available. A fresh download rebuilds the models
in a separate local folder and runs validation before test evaluation. It does
not overwrite the results used in the paper.

The setup command, run in a terminal at the repository root, is:

```text
python -m pip install -r requirements.txt
```

The code uses NumPy for the matrix operations, pandas for tables, SciPy for tied
ranks, and Matplotlib for figures. A recommendation framework is not needed here.
""")

code(r"""
from pathlib import Path
import json
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy
from IPython.display import display, Markdown, Image

# This works when Jupyter starts in either the repo or the notebooks folder.
root = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / 'run_experiment.py').exists()), None)
if root is None:
    raise FileNotFoundError('Open this notebook from the downloaded project folder.')
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import run_experiment as experiment
from src.data import load_data, split_users, training_data, profiles_for, sha256, SEED, BUDGETS
from src.models import FactorModel, genre_scores, percentiles, top_movies
from src.evaluation import metrics
import matplotlib.pyplot as plt

pd.set_option('display.max_colwidth', 70)
pd.set_option('display.precision', 5)
print(f'Python {platform.python_version()} | NumPy {np.__version__} | pandas {pd.__version__}')
""")

md(r"""
## 2. The question and the two hypotheses

The main question is whether a small rating history can improve on a list of
widely liked movies. We also want to know whether genres help when the history
is especially short.

The project plan specified two comparisons:

1. At five ratings, the hybrid has higher mean NDCG@10 than matrix factorization.
2. At twenty ratings, matrix factorization has higher mean NDCG@10 than popularity.

NDCG@10 is the primary metric because the order of the first ten suggestions
matters. Recall@10 and catalog coverage add context. A higher average is useful
evidence, but the paired differences and their intervals matter too.

The hybrid and standalone factor model each get their own validation-selected
settings. That comparison tests the complete methods. A separate comparison
keeps the hybrid's factor model fixed and removes its genre component, so we
can check the effect of genres more directly.
""")

code(r"""
ratings, movies, archive_hash = load_data(root / 'data')
splits = split_users(ratings)
train = training_data(ratings, movies, splits['train'])

data_overview = pd.Series({
    'ratings': len(ratings),
    'users': ratings.user.nunique(),
    'rated movies': ratings.movie.nunique(),
    'movie metadata records': len(movies),
    'background ratings': len(train.rating),
    'background users': len(train.user_ids),
    'background catalog': len(train.movie_ids),
    'genre dimensions': len(train.genre_names),
}, name='count')
display(data_overview.to_frame())
display(ratings.head().rename(columns={'time': 'Unix timestamp'}))
""")

md(r"""
## 3. Keeping the comparison fair

MovieLens 1M contains integer ratings from one to five stars. We use the rating,
movie ID, user ID, timestamp, and genre labels. No demographic variables are
used. Four- and five-star ratings count as positive outcomes for evaluation.

Seed 422 assigns users to three separate groups: 70% for fitting the background
models, 15% for validation, and 15% for the final test. An evaluation user never
contributes ratings to the learned movie factors or popularity counts.

For an evaluation user, we keep ratings for movies in the background catalog
and require at least 30 of them. The earliest 20 form the profile pool, with movie
ID breaking timestamp ties. We reveal the first 5, 10, or 20 ratings from that
pool. Later ratings supply the held-out targets. Users with no later positive
rating are excluded because Recall and NDCG would not have a positive target.

All **20 profile-pool movies stay out of the recommendation candidates** at
every budget. The fifteen unrevealed pool ratings at budget five are not targets.
This keeps the targets and candidates fixed while the amount of revealed
information changes. It is a controlled comparison, and it assumes we know
which movies belong to that pool.

The background users' ratings span all available dates. This setup therefore
does not simulate a single historical deployment date.
""")

code(r"""
display(pd.Series({name: len(ids) for name, ids in splits.items()}, name='assigned users').to_frame())
validation_profiles, validation_counts = profiles_for(ratings, splits['validation'], train)
display(pd.Series(validation_counts, name='validation cohort').to_frame())

example = validation_profiles[0]
assert not example.candidates[example.pool].any()
assert example.candidates[example.positives].all()
print(f'Each eligible user has {example.candidates.sum():,} candidate movies.')
print('The same candidate mask is used at all three rating budgets.')
""")

md(r"""
## 4. Four ways to score a movie

### Popularity

The simplest baseline counts the background users who gave each movie at least
four stars. Everyone starts with the same scores, although their excluded
profile-pool movies can change the final list. This baseline has no tunable
parameters and does not use a person's revealed star ratings.

### Genre similarity

Each movie has a binary genre vector $g_i$. A movie can belong to more than one
genre. For the revealed set $S_u$, the user's genre profile is

$$v_u = \sum_{i \in S_u}(r_{ui}-3)g_i.$$

A five-star rating contributes $+2$ to its genres, a one-star rating contributes
$-2$, and a three-star rating contributes zero. Candidate movies are scored with
cosine similarity:

$$s_{ui}^{genre}=\frac{v_u^Tg_i}{\|v_u\|_2\|g_i\|_2}.$$

If the profile is zero, the method falls back to popularity. Genre labels are
broad: two very different movies can have the same vector and the same score.
Ties are resolved by movie ID, not by an extra popularity score.
""")

code(r"""
budget = 5
items = example.pool[:budget]
stars = example.ratings[:budget]
profile = (stars - 3) @ train.genres[items]

display(pd.DataFrame({
    'movie': np.asarray(train.titles)[items],
    'rating': stars,
    'weight': stars - 3,
}))
display(pd.Series(profile, index=train.genre_names, name='genre profile').to_frame().T)

genre = genre_scores(train, items, stars)
top = top_movies(genre, example.candidates, train.movie_ids)
display(pd.DataFrame({'genre recommendation': np.asarray(train.titles)[top],
                      'cosine score': genre[top]}))
""")

md(r"""
### Matrix factorization

The collaborative model represents each user and movie with a short vector.
It predicts a rating using

$$\widehat r_{ui}=\mu+b_u+b_i+p_u^Tq_i.$$

Here $\mu$ is the background mean, $b_u$ and $b_i$ are user and movie biases,
and $p_u$ and $q_i$ have $k$ entries. The model minimizes the squared error on
**observed ratings**, with a penalty on the biases and factor vectors:

$$\sum_{(u,i)\in\Omega}(r_{ui}-\mu-b_u-b_i-p_u^Tq_i)^2
+\lambda\left(\sum_u(\|p_u\|^2+b_u^2)+\sum_i(\|q_i\|^2+b_i^2)\right).$$

Missing ratings are not replaced by zeros. Alternating least squares holds the
movie parameters fixed while updating users, then holds the user parameters
fixed while updating movies. Each update is a regularized least-squares problem.
The mean stays fixed at the training mean.

For a new evaluation user, the movie parameters stay fixed. Define a row of the
design matrix as $[1, q_i^T]$ and set $y_i=r_{ui}-\mu-b_i$ for the revealed
ratings. The user's bias and vector come from

$$\theta=(X^TX+\lambda I)^{-1}X^Ty.$$

The code solves this linear system rather than explicitly forming an inverse.
The intercept is penalized too, matching the training objective. This is the
connection to regularized least squares and low-rank approximation in MAT 422.

### Hybrid

The collaborative and genre scores use different scales, so we convert each
to percentile ranks within the eligible catalog. With average ranks for ties,

$$s_{ui}^{hybrid}=\alpha\,\mathrm{rankpct}(s_{ui}^{CF})
+(1-\alpha)\,\mathrm{rankpct}(s_{ui}^{genre}).$$

$\alpha=1$ gives collaborative ranking, while $\alpha=0$ gives genre ranking.
Validation chooses the weight. These scores order movies; they are not
probabilities that someone will enjoy a film.
""")

md(r"""
## 5. What counts as a good recommendation?

For user $u$, let $G_u$ be the held-out movies rated at least four stars. A
recommendation is a hit if it belongs to $G_u$.

$$\mathrm{Recall@10}_u=\frac{|\mathrm{Top10}_u\cap G_u|}{|G_u|}.$$

NDCG rewards hits near the top of the list:

$$\mathrm{DCG@10}_u=\sum_{j=1}^{10}\frac{\mathbf{1}[i_j\in G_u]}{\log_2(j+1)},
\qquad \mathrm{NDCG@10}_u=\frac{\mathrm{DCG@10}_u}{\mathrm{IDCG@10}_u}.$$

IDCG is the best possible DCG for that user's number of positive targets. We
average both metrics over users, giving each user equal weight. Catalog coverage
is the number of distinct movies recommended across the cohort divided by the
background catalog size. It measures how much of the catalog appears, not how
different the movies are within one person's list.

All eligible movies are ranked. There is no sampled negative candidate set.
Unrated movies receive no hit credit, but that does not mean the person would
dislike them. This is a limitation of the available offline feedback.
""")

code(r"""
# A tiny example makes the discount easier to check.
ndcg, recall = metrics(np.array([10, 20, 30]), np.array([10, 30]), k=3)
hand_ndcg = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
assert np.isclose(ndcg, hand_ndcg)
print(f'Two hits at ranks 1 and 3: NDCG@3 = {ndcg:.5f}, Recall@3 = {recall:.1f}')
""")

md(r"""
## 6. Validation before the final test

The factorization grid contains $k\in\{10,20,40\}$ and
$\lambda\in\{0.1,1,10\}$. The hybrid weights are
$\alpha\in\{0,0.25,0.5,0.75,1\}$. Each fit gets up to 20 alternating
least-squares iterations. An objective decrease below $10^{-4}$ relative to the
previous iteration can stop it sooner. Reaching the iteration limit does not
prove convergence or a global optimum.

For each history budget, mean validation NDCG@10 chooses a standalone factor
model and a hybrid model-weight pair. Stable ties follow the declared grid order.
The selected settings and model hashes are saved before the test users are
scored. The test results do not choose the settings.

The cell below runs the numerical and protocol checks first. They include
disjoint user groups, candidate exclusions, a hand-calculated metric example,
decreasing least-squares objectives, and the matched-model comparison.
""")

code(r"""
checks = subprocess.run(
    [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
    cwd=root, capture_output=True, text=True, check=True,
)
print(checks.stdout + checks.stderr)
""")

code(r"""
expected_signature = {
    'data_sha256': archive_hash,
    'code_sha256': experiment.code_hash(),
    'seed': SEED,
    'epochs': 20,
    'python': platform.python_version(),
    'numpy': np.__version__,
    'pandas': pd.__version__,
    'scipy': scipy.__version__,
}

run_dir = root / 'results'
frozen_path = run_dir / 'frozen_choices.json'
if frozen_path.exists():
    saved = json.loads(frozen_path.read_text())
    selected_models = {choice['model'] for methods in saved['selected'].values()
                       for choice in methods.values()}
    models_present = all((run_dir / 'models' / f'{name}.npz').exists()
                         for name in selected_models)
    if saved['signature'] != expected_signature or not models_present:
        # Rebuild locally without replacing the paper's recorded experiment.
        run_dir = root / '.qa' / 'notebook_run'
        frozen_path = run_dir / 'frozen_choices.json'

if frozen_path.exists():
    frozen = json.loads(frozen_path.read_text())
    if frozen['signature'] != expected_signature:
        raise RuntimeError('This local run uses different settings. Choose a new run_dir for a new run.')
else:
    if (run_dir / 'test_summary.csv').exists():
        raise RuntimeError('Test results exist without frozen choices. Choose a new run_dir.')
    subprocess.run([sys.executable, 'run_experiment.py', '--stage', 'validate',
                    '--out', str(run_dir), '--epochs', '20'], cwd=root, check=True)
    frozen = json.loads(frozen_path.read_text())

if frozen['signature'] != expected_signature:
    raise RuntimeError('The data, source code, environment, or settings do not match this run.')
for methods in frozen['selected'].values():
    for choice in methods.values():
        model_path = run_dir / 'models' / (choice['model'] + '.npz')
        if not model_path.exists() or sha256(model_path) != frozen['model_sha256'][model_path.name]:
            raise RuntimeError(f'The saved model is missing or changed: {model_path.name}')

if not (run_dir / 'test_run.json').exists():
    subprocess.run([sys.executable, 'run_experiment.py', '--stage', 'test',
                    '--out', str(run_dir), '--epochs', '20'], cwd=root, check=True)

test_record = json.loads((run_dir / 'test_run.json').read_text())
if test_record['signature'] != expected_signature:
    raise RuntimeError('The test results belong to a different run.')
if test_record['frozen_choices_sha256'] != sha256(frozen_path):
    raise RuntimeError('The frozen choices changed after test evaluation.')
print('Data, source, settings, selected models, and test provenance match.')
print('Results folder:', run_dir.relative_to(root))
""")

code(r"""
selected_rows = []
for budget, methods in frozen['selected'].items():
    for method, choice in methods.items():
        selected_rows.append({'ratings': int(budget), 'method': method, **choice})
display(pd.DataFrame(selected_rows).rename(columns={'weight': 'CF weight'}))

if all(choice['model'] == 'factors_40_regularization_10'
       for methods in frozen['selected'].values() for choice in methods.values()):
    display(Markdown('Every selected factor model uses **40 factors and regularization 10**, '
                     'the upper edges of the searched grid. These are the best settings among '
                     'those tested, not a demonstrated global optimum. We keep the original '
                     'grid fixed after seeing the test results; a wider search belongs to a new study.'))

cohort_rows = {}
for group in ['validation', 'test']:
    cohort_rows[group] = json.loads((run_dir / f'{group}_cohort.json').read_text())
display(pd.DataFrame(cohort_rows))
""")

md(r"""
## 7. Actual results

The following table comes directly from the saved test outputs. Every method
uses the same eligible test users, targets, and candidate catalog. Coverage is
shown as a percentage to make it easier to read.
""")

code(r"""
summary = pd.read_csv(run_dir / 'test_summary.csv')
results_table = summary.rename(columns={'budget': 'ratings', 'ndcg10': 'NDCG@10',
                                       'recall10': 'Recall@10', 'users': 'test users'}).copy()
results_table['catalog coverage (%)'] = 100 * results_table.pop('coverage')
display(results_table)
display(Image(filename=str(run_dir / 'recommendation_quality.png')))
display(Image(filename=str(run_dir / 'catalog_coverage.png')))
""")

code(r"""
best_rows = summary.loc[summary.groupby('budget').ndcg10.idxmax()]
sentences = []
for row in best_rows.itertuples():
    ties = summary[(summary.budget == row.budget) &
                   np.isclose(summary.ndcg10, row.ndcg10, rtol=0, atol=1e-12)].method.tolist()
    methods = ', '.join(ties)
    sentences.append(f'At {row.budget} ratings, the highest mean NDCG@10 is '
                     f'{row.ndcg10:.5f} ({methods}).')

popularity = summary[summary.method == 'popularity'].sort_values('budget')
if np.allclose(popularity.ndcg10, popularity.ndcg10.iloc[0]):
    sentences.append('Popularity stays unchanged because neither its scores nor the candidate sets '
                     'depend on how many pool ratings are revealed.')
display(Markdown(' '.join(sentences)))
""")

md(r"""
### Paired differences for the planned hypotheses

The bootstrap samples test users with replacement, keeping each person's two
method scores together. It uses 1,000 resamples and reports the 2.5th and 97.5th
percentiles of the mean difference. Positive values favor the method named first.

These are unadjusted 95% intervals for the two planned comparisons. They describe
variation across these users conditional on this split and the fitted models.
They do not include uncertainty from choosing a different training split or
retraining with another seed.
""")

code(r"""
comparisons = json.loads((run_dir / 'hypothesis_comparisons.json').read_text())
hypotheses = [
    ('H1: hybrid minus factorization at 5 ratings', 'hybrid_minus_factorization_at_5'),
    ('H2: factorization minus popularity at 20 ratings', 'factorization_minus_popularity_at_20'),
]
comparison_rows = []
for label, key in hypotheses:
    values = comparisons[key]
    comparison_rows.append({'comparison': label, **values})
    low, high = values['ci95_low'], values['ci95_high']
    identical_hybrid = (key == 'hybrid_minus_factorization_at_5'
                        and frozen['selected']['5']['hybrid']['weight'] == 1
                        and frozen['selected']['5']['hybrid']['model']
                        == frozen['selected']['5']['factorization']['model'])
    if identical_hybrid:
        reading = ('The selected hybrid is the same collaborative ranking, so H1 is not supported. '
                   'The zero interval follows from identical scores for every user, '
                   'not from a statistical claim that all hybrid methods are equivalent.')
    elif low > 0:
        reading = 'The interval is above zero, supporting a positive difference within this experiment.'
    elif high < 0:
        reading = 'The interval is below zero, so the result goes against the predicted direction.'
    else:
        reading = 'The interval includes zero, so this comparison does not clearly establish a gain.'
    display(Markdown(f"**{label}.** Mean difference: {values['mean_difference']:.5f}; "
                     f"95% interval: [{low:.5f}, {high:.5f}]. {reading}"))
display(pd.DataFrame(comparison_rows))
""")

md(r"""
### Does the genre component help the same factor model?

The main hybrid comparison can select a different factor model from the
standalone collaborative method. Here we hold the hybrid-selected factor model
fixed and compare its chosen mixture with collaborative-only ranking. This
removes that model-selection difference from the comparison.

The table contains both versions for each budget. The additional paired interval
at five ratings is a diagnostic comparison, separate from the two planned
hypotheses. It is also unadjusted for multiple comparisons.
""")

code(r"""
matched = pd.read_csv(run_dir / 'matched_backbone_summary.csv')
display(matched)
matched_comparison = json.loads((run_dir / 'matched_backbone_comparison.json').read_text())
effect = matched_comparison['hybrid_minus_same_backbone_at_5']
display(pd.Series(effect, name='hybrid minus the same factor model at 5 ratings').to_frame())

weight_at_five = frozen['selected']['5']['hybrid']['weight']
if weight_at_five == 1:
    display(Markdown('Validation chose a collaborative weight of **1** at five ratings. '
                     'The selected hybrid therefore contains no genre contribution at this budget. '
                     'Its matched-model difference and interval are zero by construction. '
                     'That is a deterministic identity, not an inferred genre benefit.'))
elif effect['ci95_low'] > 0:
    display(Markdown('At five ratings, the matched-model interval is above zero. '
                     'This supports a benefit from the selected genre blend for this fixed model and cohort.'))
elif effect['ci95_high'] < 0:
    display(Markdown('At five ratings, the matched-model interval is below zero. '
                     'The selected genre blend performed worse than its collaborative component alone.'))
else:
    display(Markdown('At five ratings, the matched-model interval includes zero. '
                     'There is no clear gain from adding the selected genre blend in this comparison.'))
""")

md(r"""
## 8. Checking the training behavior

The objective should decrease after an alternating least-squares iteration.
The curve below divides each model's objective by its own starting value so the
shapes are easier to compare. Different regularization strengths define different
objectives, so the plotted values do not choose the best model. Validation NDCG
does that.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4.5))
diagnostics = []
for path in sorted(run_dir.glob('factors_*_training.json')):
    info = json.loads(path.read_text())
    loss = np.asarray(info['objective'])
    assert np.all(np.diff(loss) <= 1e-6 * np.maximum(1, loss[:-1]))
    label = f"k={info['factors']}, lambda={info['regularization']:g}"
    ax.plot(np.arange(len(loss)), loss / loss[0], label=label)
    last_change = (loss[-2] - loss[-1]) / max(loss[-2], 1)
    diagnostics.append({'factors': info['factors'], 'regularization': info['regularization'],
                        'iterations': info['epochs'], 'last relative decrease': last_change,
                        'early-stop threshold met': last_change < 1e-4})
ax.set(xlabel='Complete alternating iterations', ylabel='Objective / starting objective',
       title='Training objective decreases across the grid')
ax.legend(frameon=False, fontsize=8, ncol=3)
fig.tight_layout()
from io import BytesIO
plot_image = BytesIO()
fig.savefig(plot_image, format='png', dpi=150)
display(Image(data=plot_image.getvalue()))
plt.close(fig)
display(pd.DataFrame(diagnostics))
""")

md(r"""
## 9. Trying an editable movie profile

The ratings below are a **fictional example**, not my viewing history and not
another test result. They only show how a new five-rating profile goes through
the selected model. Replace the ratings or movie IDs to try another profile.
The printed titles make it clear which films the IDs refer to.

This demonstration excludes the five rated movies. Unlike the controlled
experiment, there is no known twenty-movie pool to exclude. It uses the
five-rating hybrid settings already selected on validation, and it does not
retune anything from these recommendations.
""")

code(r"""
# Example inputs only. These are not claims about anyone's actual ratings.
my_example = {1: 5, 260: 5, 1196: 4, 1210: 4, 589: 3}
demo_ids = np.array(list(my_example))
demo_ratings = np.array(list(my_example.values()), dtype=float)
if len(demo_ids) != 5 or not np.isin(demo_ids, train.movie_ids).all():
    raise ValueError('Use five different movie IDs from the background catalog.')
if not np.isfinite(demo_ratings).all() or not np.isin(demo_ratings, [1, 2, 3, 4, 5]).all():
    raise ValueError('Each rating should be a whole number from 1 to 5.')
demo_items = np.searchsorted(train.movie_ids, demo_ids)
display(pd.DataFrame({'movie ID': demo_ids,
                      'movie': np.asarray(train.titles)[demo_items],
                      'example rating': demo_ratings}))

choice = frozen['selected']['5']['hybrid']
model = FactorModel.load(run_dir / 'models' / (choice['model'] + '.npz'))
eligible = np.ones(len(train.movie_ids), dtype=bool)
eligible[demo_items] = False
cf = model.scores(demo_items, demo_ratings)
genre = genre_scores(train, demo_items, demo_ratings)
alpha = choice['weight']
combined = alpha * percentiles(cf, eligible) + (1 - alpha) * percentiles(genre, eligible)
recommendations = top_movies(combined, eligible, train.movie_ids)
assert not np.isin(recommendations, demo_items).any()
display(pd.DataFrame({'rank': np.arange(1, 11),
                      'movie': np.asarray(train.titles)[recommendations],
                      'ranking score': combined[recommendations]}))
""")

md(r"""
## 10. What the experiment can and cannot tell us

This study compares four straightforward methods under the same rating limits.
The useful conclusion comes from their measured rankings and uncertainty, even
if a more complicated method fails to beat popularity. A hybrid is allowed to
choose weight one; selecting it does not automatically show that genres helped.

Several limits matter when interpreting the tables:

- The users were active enough to leave at least 30 known-catalog ratings and
  at least one held-out positive. They are not a representative sample of every
  person opening a movie app for the first time.
- The fixed twenty-movie exclusion pool makes the history budgets comparable,
  but gives the evaluation knowledge of which movies belong to that pool.
- MovieLens 1M is an older benchmark. Its catalog, participants, and rating
  behavior do not describe today's streaming services or cinema releases.
- An unrated recommendation cannot score a hit. Offline evaluation cannot
  directly measure whether a viewer would enjoy an unseen suggestion.
- The split is by user, not by a single global time cutoff. Background ratings
  can occur later than an evaluation user's profile ratings.
- The model grid, one seed, and twenty-iteration limit keep the study manageable.
  The results do not establish the best possible recommender or include the
  variability of many independent training runs.
- Catalog coverage is a second view of the recommendations, not a substitute
  for relevance or a measure of within-list diversity.

A useful next study would repeat the comparison across user splits, use a
strict global time split, and test richer movie descriptions. That would answer
questions this controlled experiment leaves open, without changing its test
results after seeing them.
""")

md(r"""
## References and project files

- Harper, F. M., and Konstan, J. A. (2015). *The MovieLens Datasets: History and Context.*
  [Paper](https://doi.org/10.1145/2827872) |
  [MovieLens 1M data and terms](https://grouplens.org/datasets/movielens/1m/)
- Koren, Y., Bell, R., and Volinsky, C. (2009). *Matrix Factorization Techniques for
  Recommender Systems.* [Paper](https://doi.org/10.1109/MC.2009.263)
- Burke, R. (2002). *Hybrid Recommender Systems: Survey and Experiments.*
  [Paper](https://doi.org/10.1023/A:1021240730564)
- Krichene, W., and Rendle, S. (2020). *On Sampled Metrics for Item Recommendation.*
  [Paper](https://doi.org/10.1145/3394486.3403226)

The implementation is in `src/` and `run_experiment.py`. Recorded outputs are in
`results/`; the full interpretation and additional references are in `report/`.
The repository also includes the project workflow and iteration record. The
original disclosure statement remains in the unchanged submitted project plan.
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.13'},
})
for index, cell in enumerate(notebook.cells):
    cell['id'] = f'cell-{index + 1:02d}'
target = ROOT / 'notebooks' / 'after_the_credits.ipynb'
target.parent.mkdir(exist_ok=True)
nbf.validate(notebook)
nbf.write(notebook, target)
print(f'Wrote {len(cells)} cells to {target}')
