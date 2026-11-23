import unittest
from unittest.mock import patch
import tempfile
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data import split_users, training_data, profiles_for
from src.models import fit_factors, FactorModel, genre_scores, percentiles, top_movies
from src.evaluation import metrics, paired_interval, evaluate
import run_experiment


class ProjectChecks(unittest.TestCase):
    def setUp(self):
        self.ratings = pd.DataFrame([(u, i, 1+(u+i)%5, i)
            for u in range(15) for i in range(40)], columns=['user','movie','rating','time'])
        self.movies = pd.DataFrame({'movie':range(40), 'title':[str(i) for i in range(40)],
            'genres':['Drama|Comedy' if i%2 else 'Action' for i in range(40)]}).set_index('movie')
        self.train = training_data(self.ratings, self.movies, np.arange(8))

    def test_splits_are_disjoint_and_repeatable(self):
        first, second = split_users(self.ratings), split_users(self.ratings)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(len(set(first['train']) & set(first['validation'])), 0)
        self.assertEqual(len(set(first['train']) & set(first['test'])), 0)
        self.assertEqual(len(set(first['test']) & set(first['validation'])), 0)
        self.assertEqual(sum(map(len, first.values())), 15)

    def test_heldout_users_cannot_change_training(self):
        changed = self.ratings.copy()
        changed.loc[changed.user >= 8, 'rating'] = 1
        other = training_data(changed, self.movies, np.arange(8))
        np.testing.assert_array_equal(other.rating, self.train.rating)
        np.testing.assert_array_equal(other.popularity, self.train.popularity)

    def test_profile_movies_and_targets_do_not_overlap(self):
        profiles, counts = profiles_for(self.ratings, np.arange(8,15), self.train)
        self.assertEqual(counts['evaluated_users'], 7)
        for p in profiles:
            self.assertEqual(len(p.pool), 20)
            self.assertFalse(p.candidates[p.pool].any())
            self.assertTrue(p.candidates[p.positives].all())
            self.assertFalse(np.isin(p.pool,p.positives).any())
            self.assertEqual(p.candidates.sum(),20)

    def test_ranking_metrics_by_hand(self):
        ndcg, recall = metrics(np.array([3,2,1]), np.array([3,1]), k=3)
        self.assertAlmostEqual(ndcg, (1 + .5)/(1 + 1/np.log2(3)))
        self.assertEqual(recall,1.)
        self.assertEqual(metrics(np.array([3,1,2]), np.array([3,1]),k=3),(1.,1.))
        with self.assertRaises(ValueError): metrics(np.array([1]),np.array([]))

    def test_factor_objective_and_roundtrip(self):
        model = fit_factors(self.train,factors=3,strength=1.,epochs=5)
        self.assertTrue(np.all(np.diff(model.history) <= 1e-6))
        before = model.scores(np.arange(5),np.array([1,2,3,4,5]))
        self.assertTrue(np.isfinite(before).all())
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.npz'
            model.save(path)
            after=FactorModel.load(path).scores(np.arange(5),np.array([1,2,3,4,5]))
        np.testing.assert_allclose(before,after)

    def test_zero_genre_profile_falls_back(self):
        np.testing.assert_array_equal(genre_scores(self.train,np.arange(5),np.full(5,3.)),self.train.popularity)

    def test_candidates_and_ties(self):
        scores=np.array([9.,3.,3.,2.]); eligible=np.array([False,True,True,True])
        ids=np.array([1,40,20,10])
        np.testing.assert_array_equal(top_movies(scores,eligible,ids,k=2),[2,1])
        ranks=percentiles(scores,eligible)
        self.assertEqual(ranks[1],ranks[2])
        self.assertEqual(ranks[0],0.)

    def test_paired_bootstrap_uses_matching_users(self):
        a=pd.DataFrame({'user':[1,2,3],'ndcg10':[.2,.3,.4]})
        b=pd.DataFrame({'user':[3,1,2],'ndcg10':[.3,.1,.2]})
        result=paired_interval(a,b)
        for field in ['mean_difference','ci95_low','ci95_high']:
            self.assertAlmostEqual(result[field],.1)

    def test_hybrid_endpoints_match_their_components(self):
        profiles, _ = profiles_for(self.ratings, np.arange(8, 15), self.train)
        model = fit_factors(self.train, factors=3, strength=1., epochs=3)
        for budget in (5, 10, 20):
            base, base_rows = evaluate(self.train, profiles, budget)
            scores, rows = evaluate(self.train, profiles, budget, model, (0., 1.))
            self.assertEqual(scores['factorization'], scores['hybrid_1'])
            self.assertEqual(base['genre'], scores['hybrid_0'])
            pd.testing.assert_frame_equal(rows['factorization'], rows['hybrid_1'])
            pd.testing.assert_frame_equal(base_rows['genre'], rows['hybrid_0'])

    def test_candidate_exclusion_applies_to_every_method(self):
        profiles, _ = profiles_for(self.ratings, np.arange(8, 15), self.train)
        model = fit_factors(self.train, factors=3, strength=1., epochs=3)
        for profile in profiles:
            for budget in (5, 10, 20):
                items, ratings = profile.pool[:budget], profile.ratings[:budget]
                cf = model.scores(items, ratings)
                genre = genre_scores(self.train, items, ratings)
                blended = .5 * percentiles(cf, profile.candidates) + .5 * percentiles(genre, profile.candidates)
                for scores in (self.train.popularity, genre, cf, blended):
                    selected = top_movies(scores, profile.candidates, self.train.movie_ids)
                    self.assertEqual(len(selected), 10)
                    self.assertFalse(np.isin(selected, profile.pool).any())

    def test_rejected_test_run_keeps_validation_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            run_experiment.write_json(folder / 'frozen_choices.json', {'signature': {'old': True}})
            for name in ['split_users.json', 'data_manifest.json']:
                (folder / name).write_text('original validation record', encoding='utf-8')
            with patch('sys.argv', ['run_experiment.py', '--stage', 'test', '--out', temp]), \
                 patch.object(run_experiment, 'load_data', return_value=(self.ratings, self.movies, 'new')):
                with self.assertRaisesRegex(RuntimeError, 'changed after validation'):
                    run_experiment.main()
            for name in ['split_users.json', 'data_manifest.json']:
                self.assertEqual((folder / name).read_text(), 'original validation record')

    def test_empty_test_cohort_has_a_clear_error(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            run_experiment.write_json(folder / 'frozen_choices.json', {'signature': {'same': True}})
            with patch.object(run_experiment, 'profiles_for', return_value=([], {})):
                with self.assertRaisesRegex(RuntimeError, 'No eligible test users'):
                    run_experiment.test(self.train, self.ratings, {'test': []}, {'same': True}, folder)
            self.assertFalse((folder / 'test_cohort.json').exists())

    def test_matched_backbone_outputs_stay_separate_from_primary_results(self):
        model = fit_factors(self.train, factors=3, strength=1., epochs=3)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'models').mkdir()
            path = folder / 'models' / 'small_model.npz'
            model.save(path)
            signature = {'fixture': True}
            choices = {str(b): {
                'factorization': {'model': 'small_model', 'weight': None},
                'hybrid': {'model': 'small_model', 'weight': a},
            } for b, a in [(5, 1.), (10, .5), (20, 0.)]}
            run_experiment.write_json(folder / 'frozen_choices.json', {
                'signature': signature, 'selected': choices,
                'model_sha256': {path.name: run_experiment.sha256(path)},
            })
            with patch.object(run_experiment, 'make_plots'), patch('builtins.print'):
                run_experiment.test(self.train, self.ratings, {'test': np.arange(8, 15)}, signature, folder)
            primary = pd.read_csv(folder / 'test_summary.csv')
            matched = pd.read_csv(folder / 'matched_backbone_summary.csv')
            self.assertEqual(len(primary), 12)
            self.assertEqual(set(primary.method), {'popularity', 'genre', 'factorization', 'hybrid'})
            self.assertEqual(len(matched), 6)
            self.assertEqual(set(matched.budget), {5, 10, 20})
            self.assertEqual(set(matched.model), {'small_model'})
            for budget in (5, 10, 20):
                a = pd.read_csv(folder / f'matched_backbone_hybrid_{budget}_users.csv')
                b = pd.read_csv(folder / f'test_hybrid_{budget}_users.csv')
                pd.testing.assert_frame_equal(a, b)
            interval = json.loads((folder / 'matched_backbone_comparison.json').read_text())
            for field in ['mean_difference', 'ci95_low', 'ci95_high']:
                self.assertEqual(interval['hybrid_minus_same_backbone_at_5'][field], 0.)


if __name__ == '__main__': unittest.main()
