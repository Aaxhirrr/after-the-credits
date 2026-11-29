# Working record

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

I picked movies because I watch several every week and wanted to know how much a recommendation could improve after just a few ratings. I used the same three history sizes throughout the project: 5, 10, and 20 ratings per viewer. I compared each personalized method with a popularity ranking to see whether those extra ratings actually helped.

## Planning correction

I asked for a plan first. When Codex started implementing it, I paused the work and went back to the comparison I wanted to run. I wanted the same viewers, candidate movies, and held-out targets at all three history sizes. Once I had reviewed that design, I moved on to implementation.

## Model and evaluation review

I wanted to know whether adding genres actually helped. If we tuned the hybrid and factorization models separately, a difference in their rankings could come from either the genre blend or the model settings. Before scoring the test users, we added a comparison that kept the fitted factor model fixed and changed only the genre weight.

I also checked what we could say about the training run. We stopped after twenty iterations, and the selected model was still above the stopping tolerance. I reported the iteration count and the objective history. I also clarified how we split the data: each viewer belonged to one group, but ratings from different groups could still overlap in time.

## Code corrections

We added checks for two things that could invalidate the results: an empty evaluation group and a mismatch between the saved model settings and the code or data. We also fixed the source line endings so checking out the same code on another machine would preserve its fingerprint. To check the rankings, we compared the metrics with small examples worked out by hand and tested how the code handled excluded movies and ties.
