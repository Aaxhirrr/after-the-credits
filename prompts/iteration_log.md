# Working record

This is a short record of the actual project decisions and checks, not a reconstructed chat transcript. The original disclosure in the submitted proposal is preserved unchanged.

## Direction

The author selected movies because of a personal interest in cinema and asked for a stronger movie-based project. The submitted proposal set the comparison: popularity, genre similarity, matrix factorization, and a hybrid, with 5, 10, and 20 revealed ratings. It included two hypotheses and a fixed validation grid.

## Scope correction

An initial instruction to lay out the next steps was interpreted as permission to implement. The author corrected that interpretation. The partial implementation was stopped, the public homework pull request was closed without merging, and its branch was removed. Full implementation later resumed only after the author explicitly requested the completed project and a private repository.

## Model and evaluation review

A representative review request was: "Review ... for scientific/math bugs, leakage, metric/design issues, reproducibility." The review found that independently tuning factorization and hybrid cannot isolate the effect of genres. The experiment therefore adds a comparison between the selected hybrid and the same factor model without the blend. This change was made before test scoring.

The review also found that twenty iterations do not necessarily satisfy the numerical stopping criterion. The report therefore describes an iteration budget and shows the objective histories, rather than claiming convergence. User-disjoint training is documented separately from global temporal separation, which this experiment does not provide.

## Code corrections

The implementation protects frozen outputs against mismatched code or data, rejects empty evaluation cohorts, and fixes source line endings so an ordinary checkout does not change the code fingerprint. Tests check ranking metrics against hand calculations, excluded candidates, deterministic ties, disjoint users, objective decrease, and model save/load behavior.

## Writing and review

The author requested clear explanations in a conversational academic tone, modest use of first person, and straightforward code. Results and interpretations come from executed output files. No invented ratings are presented as the author's personal preferences; the optional demonstration is labeled fictional.

## Original statement

The author edited the proposal's AI-use statement and instructed that it remain unchanged and not be inspected. The submitted proposal is retained as an unchanged file. It is separate from this record of implementation decisions.
