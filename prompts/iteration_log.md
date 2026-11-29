# Working record

This is a short record of the actual project decisions and checks, not a reconstructed chat transcript. The original disclosure in the submitted proposal is preserved unchanged.

## Representative prompts

These examples reconstruct the opening exchanges from each phase. The [paper](../report/After_the_Credits_Final_Report.pdf#page=8) explains how each exchange affected the work on pages 8 through 10.

### 1. Initial research

**prompt** i came across movielens while looking into movie recommendation datasets. is there a way we can use it to study what happens when someone has only rated a few movies? i’m curious how many ratings it takes before a personal recommendation is more useful than a list of popular movies.

**follow-up** how would we tell whether the recommendations were good? say we show the model five ratings from one viewer. could we hold back other movies they rated highly and check how close those movies get to the top of the list?

### 2. Discussing the plan and correcting the scope

**prompt** before we build anything, walk me through what each method would do for the same viewer. if we already have a popularity ranking, what does a genre profile add? what can matrix factorization pick up that genre labels might miss? then explain what we’d learn by combining the two.

**follow-up** back up a step. i asked for a plan and you’ve already started implementing it. undo that work and show me the comparison first. when we go from five ratings to ten or twenty, what exactly changes for the viewer, and what stays fixed?

### 3. Directing implementation

**prompt** use the reviewed plan and build it in the private repo. check the image i added of my pseudocode. the idea is to start with one test viewer. fix the movies we’ll rank and the liked movies we’ll score against. then go through 5, 10, and 20 ratings, run all four methods at each step, and save that viewer’s scores before averaging anything.

**follow-up** can i trace a number in the final table back to the viewers who contributed to it? also check the popularity row. that method never uses the viewer’s ratings, so if its score changes between five and twenty, i want to know why.

### 4. Reviewing the work before my own review

**prompt** review the experiment yourself before handing it back to me for a human review. check whether any test ratings influenced model selection, work through a small ranking example by hand, and compare the numbers in the paper with the saved results. flag any conclusion that goes further than the experiment supports.

**follow-up** the hybrid and matrix factorization have the same scores. can you trace that back to the settings selected on validation? if we want to say what genres contributed, can we compare the hybrid with the exact same fitted model and change only the genre weight?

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
