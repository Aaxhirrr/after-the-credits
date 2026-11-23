"""Make descriptive figures after the frozen models have been tested."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import BUDGETS, load_data, profiles_for, sha256, training_data

LABELS = {'popularity': 'Popularity', 'genre': 'Genre',
          'factorization': 'Factorization', 'hybrid': 'Hybrid'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='utf-8')


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError('There are no observations to summarize.')
    return {name: float(value) for name, value in zip(
        ['min', 'q25', 'median', 'q75', 'q90', 'max'],
        np.quantile(values, [0, .25, .5, .75, .9, 1]))}


def save_figure(fig, out, name, title):
    fig.tight_layout()
    fig.savefig(out / name, dpi=190, metadata={'Software': None, 'Title': title})
    plt.close(fig)


def training_curves(results, out):
    records = [read_json(p) for p in sorted(results.glob('factors_*_training.json'))]
    if len(records) != 9:
        raise ValueError('The complete nine-model validation run is required.')
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharey=True)
    rows = []
    for ax, factors in zip(axes, [10, 20, 40]):
        for record in sorted(records, key=lambda r: r['regularization']):
            if record['factors'] != factors:
                continue
            history = np.asarray(record['objective'], dtype=float)
            if not np.isfinite(history).all() or history[0] <= 0:
                raise ValueError('A training objective is missing or invalid.')
            relative_step = (history[-2] - history[-1]) / max(1., history[-2])
            rows.append({'factors': factors, 'regularization': record['regularization'],
                         'epochs': record['epochs'], 'initial_objective': history[0],
                         'final_objective': history[-1], 'last_relative_decrease': relative_step,
                         'reached_stopping_tolerance': bool(relative_step < 1e-4),
                         'monotone': bool(np.all(np.diff(history) <= 1e-6 * np.maximum(1., history[:-1])))})
            ax.plot(np.arange(len(history)), history / history[0],
                    label=f"lambda = {record['regularization']:g}")
        ax.set(title=f'{factors} factors', xlabel='ALS iteration')
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('Objective / initial objective')
    save_figure(fig, out, 'training_objectives.png', 'Training objective by iteration')
    pd.DataFrame(rows).to_csv(out / 'training_diagnostics.csv', index=False)
    return rows


def validation_figures(results, out):
    grid = pd.read_csv(results / 'validation_grid.csv')
    cf = grid[grid.method == 'factorization'].copy()
    parts = cf.model.str.extract(r'factors_(\d+)_regularization_([\d.]+)')
    cf['factors'] = parts[0].astype(int)
    cf['regularization'] = parts[1].astype(float)
    if len(cf) != 27 or grid.ndcg10.isna().any():
        raise ValueError('Validation results are incomplete.')
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4), sharey=True)
    low, high = cf.ndcg10.min(), cf.ndcg10.max()
    for ax, budget in zip(axes, BUDGETS):
        table = cf[cf.budget == budget].pivot(index='factors', columns='regularization', values='ndcg10')
        table = table.reindex(index=[10, 20, 40], columns=[.1, 1., 10.])
        if table.isna().any().any():
            raise ValueError('A validation grid cell is missing.')
        ax.imshow(table, cmap='Blues', vmin=low, vmax=high, aspect='auto')
        for row in range(3):
            for column in range(3):
                value = table.iloc[row, column]
                ax.text(column, row, f'{value:.4f}', ha='center', va='center', fontsize=9,
                        color='white' if value > low + .6 * (high-low) else '#111111')
        ax.set(title=f'{budget} ratings', xlabel='Regularization (lambda)',
               xticks=[0, 1, 2], xticklabels=['0.1', '1', '10'],
               yticks=[0, 1, 2], yticklabels=['10', '20', '40'])
    axes[0].set_ylabel('Factors')
    save_figure(fig, out, 'validation_factor_grid.png', 'Validation NDCG@10 for factorization')
    hybrid = grid[grid.method == 'hybrid']
    envelope = hybrid.groupby(['budget', 'weight'], as_index=False).ndcg10.max()
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for budget, frame in envelope.groupby('budget'):
        ax.plot(frame.weight, frame.ndcg10, marker='o', label=f'{budget} ratings')
    ax.set(xlabel='Collaborative weight (alpha)', ylabel='Best validation NDCG@10 across factor models',
           xticks=[0, .25, .5, .75, 1], title='Validation sensitivity to the blend')
    ax.legend(frameon=False)
    save_figure(fig, out, 'validation_blend_sensitivity.png', 'Validation blend sensitivity')
    envelope.to_csv(out / 'validation_weight_envelope.csv', index=False)


def test_figures(results, out, summary):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    styles = {'popularity': ('-', 'o'), 'genre': ('-', 's'),
              'factorization': ('-', 'o'), 'hybrid': ('--', 'x')}
    cf_recall = summary[summary.method == 'factorization'].sort_values('budget').recall10.to_numpy()
    hybrid_recall = summary[summary.method == 'hybrid'].sort_values('budget').recall10.to_numpy()
    same_recall = np.allclose(cf_recall, hybrid_recall, rtol=0, atol=1e-12)
    for method, frame in summary.groupby('method', sort=False):
        frame = frame.sort_values('budget')
        line, marker = styles[method]
        label = LABELS[method]
        if method == 'hybrid' and same_recall:
            label += ' (overlaps factorization)'
        ax.plot(frame.budget, frame.recall10, linestyle=line, marker=marker,
                markersize=7, label=label)
    ax.set(xlabel='Ratings revealed per user', ylabel='Mean Recall@10', xticks=BUDGETS,
           title='How many held-out favorites were found?')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(.02, .16), fontsize=9)
    save_figure(fig, out, 'recall_by_history.png', 'Recall by revealed history')
    comparisons = [
        ('H1: hybrid minus factorization, 5 ratings', 'test_hybrid_5_users.csv', 'test_factorization_5_users.csv'),
        ('H2: factorization minus popularity, 20 ratings', 'test_factorization_20_users.csv', 'test_popularity_20_users.csv'),
        ('Matched model: hybrid minus factorization, 5 ratings',
         'matched_backbone_hybrid_5_users.csv', 'matched_backbone_factorization_5_users.csv'),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8.6))
    rows = []
    for ax, (label, left_name, right_name) in zip(axes, comparisons):
        left, right = pd.read_csv(results / left_name), pd.read_csv(results / right_name)
        joined = left.merge(right, on='user', suffixes=('_left', '_right'), validate='one_to_one')
        if len(joined) != len(left) or len(joined) != len(right):
            raise ValueError('Paired comparisons must use exactly the same users.')
        difference = (joined.ndcg10_left - joined.ndcg10_right).to_numpy()
        wins, losses = int((difference > 1e-12).sum()), int((difference < -1e-12).sum())
        ties = len(difference) - wins - losses
        rows.append({'comparison': label, 'users': len(difference), 'wins': wins,
                     'ties': ties, 'losses': losses, 'mean_difference': float(difference.mean()),
                     'median_difference': float(np.median(difference)),
                     'win_fraction': wins / len(difference)})
        bound = max(.05, float(np.max(np.abs(difference))))
        ax.hist(difference, bins=np.linspace(-bound, bound, 32), color='#38688f')
        ax.axvline(0, color='#222222', linewidth=1)
        ax.set(title=label, xlabel='Per-user NDCG@10 difference', ylabel='Users')
        ax.text(.98, .9, f'{wins} wins / {ties} ties / {losses} losses', ha='right', va='top',
                transform=ax.transAxes, fontsize=9)
        if left_name == 'test_factorization_20_users.csv':
            single, detail = plt.subplots(figsize=(7.4, 4.2))
            detail.hist(difference, bins=np.linspace(-bound, bound, 32), color='#38688f')
            detail.axvline(0, color='#222222', linewidth=1.3, label='No difference')
            detail.axvline(difference.mean(), color='#b55b32', linewidth=1.8, linestyle='--',
                           label=f'Mean difference = {difference.mean():.4f}')
            detail.set(title='Factorization minus popularity at 20 ratings',
                       xlabel='Per-user NDCG@10 difference', ylabel='Users')
            detail.text(.98, .94, f'{wins} wins / {ties} ties / {losses} losses',
                        ha='right', va='top', transform=detail.transAxes, fontsize=10)
            detail.legend(frameon=False, loc='upper left', fontsize=9)
            save_figure(single, out, 'factorization_popularity_differences.png',
                        'Factorization minus popularity at 20 ratings')
    save_figure(fig, out, 'paired_user_differences.png', 'Distribution of paired NDCG differences')
    pd.DataFrame(rows).to_csv(out / 'paired_user_comparisons.csv', index=False)
    return rows


def data_diagnostics(results, out, expected_hash):
    ratings, movies, archive_hash = load_data(ROOT / 'data')
    if archive_hash != expected_hash:
        raise ValueError('The dataset differs from the one used for the test results.')
    splits = {name: np.asarray(users) for name, users in read_json(results / 'split_users.json').items()}
    train = training_data(ratings, movies, splits['train'])
    rating_counts = ratings.rating.value_counts().sort_index()
    user_counts = ratings.groupby('user').size()
    movie_counts = pd.Series(np.bincount(train.item))
    positive_counts = pd.Series(train.popularity)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    axes[0].bar(rating_counts.index, rating_counts.values / 1000, color='#38688f')
    axes[0].set(xlabel='Rating (stars)', ylabel='Ratings (thousands)', xticks=[1, 2, 3, 4, 5],
                title='All ratings')
    axes[1].hist(user_counts, bins=np.geomspace(user_counts.min(), user_counts.max() + 1, 25), color='#548a72')
    axes[1].set(xlabel='Ratings per user (log scale)', ylabel='Users', xscale='log', title='User activity')
    axes[2].hist(movie_counts, bins=np.geomspace(1, movie_counts.max() + 1, 25), color='#ab754c')
    axes[2].set(xlabel='Training ratings per movie (log scale)', ylabel='Movies', xscale='log', title='Catalog activity')
    save_figure(fig, out, 'data_overview.png', 'MovieLens data overview')
    pd.DataFrame({'rating': rating_counts.index, 'count': rating_counts.values,
                  'fraction': rating_counts.values / len(ratings)}).to_csv(out / 'rating_distribution.csv', index=False)
    cohorts = {}
    for name in ['validation', 'test']:
        profiles, counts = profiles_for(ratings, splits[name], train)
        if counts != read_json(results / f'{name}_cohort.json'):
            raise ValueError(f'The {name} cohort no longer matches the experiment.')
        all_rows = ratings[ratings.user.isin(splits[name])]
        outside = ~all_rows.movie.isin(train.movie_ids)
        cohorts[name] = {**counts, 'assigned_ratings': len(all_rows),
                         'ratings_outside_training_catalog': int(outside.sum()),
                         'distinct_movies_outside_training_catalog': int(all_rows.loc[outside, 'movie'].nunique()),
                         'heldout_positive_count_quantiles': quantiles([len(p.positives) for p in profiles]),
                         'candidate_count_quantiles': quantiles([int(p.candidates.sum()) for p in profiles])}
    return {
        'data_sha256': archive_hash, 'ratings': len(ratings), 'users': len(user_counts),
        'metadata_movies': len(movies), 'rated_movies': int(ratings.movie.nunique()),
        'metadata_movies_without_ratings': int(len(movies) - ratings.movie.nunique()),
        'training_catalog_movies': len(train.movie_ids),
        'rated_movies_outside_training_catalog': int(ratings.movie.nunique() - len(train.movie_ids)),
        'ratings_per_user_quantiles': quantiles(user_counts),
        'training_ratings_per_movie_quantiles': quantiles(movie_counts),
        'training_positive_counts_per_movie_quantiles': quantiles(positive_counts),
        'training_catalog_movies_without_positive_ratings': int((positive_counts == 0).sum()),
        'observed_density_over_rated_movies': len(ratings) / (len(user_counts) * ratings.movie.nunique()),
        'positive_rating_fraction': float((ratings.rating >= 4).mean()),
        'rating_mean': float(ratings.rating.mean()),
        'timestamp_min_utc': pd.to_datetime(ratings.time.min(), unit='s', utc=True).isoformat(),
        'timestamp_max_utc': pd.to_datetime(ratings.time.max(), unit='s', utc=True).isoformat(),
        'cohorts': cohorts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    results = args.results
    # A finished test record keeps these plots separate from model selection.
    run = read_json(results / 'test_run.json')
    if sha256(results / 'frozen_choices.json') != run['frozen_choices_sha256']:
        raise ValueError('Frozen choices do not match the recorded test run.')
    summary = pd.read_csv(results / 'test_summary.csv')
    expected = {(budget, method) for budget in BUDGETS for method in LABELS}
    actual = set(zip(summary.budget, summary.method))
    if len(summary) != 12 or actual != expected:
        raise ValueError('All four methods and all three budgets must be present.')
    if not summary[['ndcg10', 'recall10', 'coverage']].apply(lambda s: s.between(0, 1).all()).all():
        raise ValueError('A ranking metric is outside its expected range.')
    out = results / 'diagnostics'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    training = training_curves(results, out)
    validation_figures(results, out)
    paired = test_figures(results, out, summary)
    data = data_diagnostics(results, out, run['signature']['data_sha256'])
    captions = {
        'training_objectives.png': 'Regularized training objective divided by its own initial value. Each line is a separate fit; decreasing values do not prove a global optimum or convergence.',
        'validation_factor_grid.png': 'Mean validation NDCG@10 for each factor count and regularization value. All panels use the same color scale.',
        'validation_blend_sensitivity.png': 'At each collaborative weight, the curve shows the best validation NDCG@10 across the nine factor models. This is a validation envelope, not a fixed-model ablation or a test comparison.',
        'recall_by_history.png': 'Mean test Recall@10 on the same eligible users and candidate sets at each history budget.',
        'paired_user_differences.png': 'Individual paired NDCG@10 differences for the two planned comparisons and the matched-model ablation. Positive values favor the first method; ties use an absolute tolerance of 1e-12.',
        'factorization_popularity_differences.png': 'Paired test-user NDCG@10 differences between factorization and popularity with 20 revealed ratings. Positive values favor factorization. The solid line marks zero and the dashed line marks the mean; ties use an absolute tolerance of 1e-12.',
        'data_overview.png': 'Rating frequencies use the full dataset; user activity uses all ratings; movie activity uses only background training ratings. Activity axes are logarithmic.',
    }
    write_json(out / 'diagnostics.json', {'scope': 'Descriptive analysis after frozen test scoring; no model selection changes.',
        'test_run_sha256': sha256(results / 'test_run.json'), 'data': data,
        'training': training, 'paired_comparisons': paired, 'figure_captions': captions})
    print(f'Diagnostics written to {out}')
    print(f"Dataset: {data['ratings']:,} ratings, {data['rated_movies']:,} rated movies")
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == '__main__':
    main()
