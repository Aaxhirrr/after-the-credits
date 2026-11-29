# Study protocol

## Question

How do popularity, genre similarity, regularized matrix factorization, and a weighted hybrid compare when only 5, 10, or 20 ratings from an established MovieLens user are revealed?

The two proposal hypotheses are higher mean NDCG@10 for the tuned hybrid than tuned factorization at five ratings, and higher mean NDCG@10 for factorization than popularity at twenty. A separate matched-model comparison checks the hybrid against its own collaborative model without the genre blend. This separates the blend from choosing a different factor model.

## Fixed design

- MovieLens 1M, seed 422, disjoint 70/15/15 background, validation, and test user groups.
- Fit movie parameters on background users only. The catalog consists of their rated movies.
- Evaluation users need at least 30 ratings in that catalog and at least one positive held-out rating. A rating of 4 or 5 is positive.
- Sort ratings by timestamp, then movie ID. The first twenty form a profile pool. Later ratings provide the targets.
- Reveal the first 5, 10, or 20 profile ratings. Exclude all twenty pool movies from candidates at every budget. This keeps candidates and targets constant across budgets.
- Rank the full eligible catalog. Break score ties by movie ID. Unrated candidates count as non-hits, not known dislikes.
- Tune 10, 20, or 40 factors and regularization 0.1, 1, or 10 using validation NDCG@10. Use up to twenty alternating ridge updates with an early-stop relative objective change of 0.0001.
- Hybrid weights on the collaborative percentile score: 0, 0.25, 0.5, 0.75, 1. Tune separately at each history budget. Stable grid order breaks validation ties.
- Freeze all choices and hashes before scoring test users. Do not revise these choices using test results.
- Report NDCG@10, Recall@10, catalog coverage, cohort exclusions, training objectives, and the complete validation grid.
- Use 1,000 paired user bootstrap resamples for the two hypotheses and the supplementary matched-model contrast at five ratings. Intervals are unadjusted and conditional on this split and fitted models.

## Boundaries

This is a simulated limited-history study of established users. It does not evaluate genuinely new viewers, newly released movies, a global chronological deployment, or viewing satisfaction. Background training can include ratings later than an evaluation user's profile. Coverage measures the fraction of catalog movies recommended to anyone, not fairness or diversity within each list.

## Changes before final test scoring

The review added the matched-model comparison, explicit empty-cohort protection, provenance checks before result writes, and normalized source line endings. These changes were made before the final test run. No hypothesis was rewritten to fit test outcomes.
