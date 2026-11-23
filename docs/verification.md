# Verification record

Checked November 22, 2026.

- All thirteen numerical and protocol tests passed.
- The complete nine-model validation grid ran before final test scoring. The frozen choices were committed before the test stage.
- The notebook ran all fourteen code cells in sequence with Python 3.13.7 and no error outputs. Three figures are embedded as PNG output.
- A fresh copy reran test scoring from the frozen selected model. All twenty-six regenerated outputs matched the originals byte for byte.
- A separate clean run refitted all nine models without cached models. All nine model files, validation choices, aggregate results, and eighteen per-user tables matched exactly; maximum numerical difference was 0.0.
- Independently recomputed every per-user metric for popularity, genre, and factorization at all three budgets. Maximum numerical difference was 3.33e-16.
- Independently checked thirty new-user fits with augmented least squares. Maximum prediction difference was 1.07e-14.
- All nine objective histories decrease monotonically; the report does not claim convergence for the selected twenty-iteration fit.
- The paper's numerical statements and all rubric sections were reviewed against the actual output files.
- All twenty new report pages were rendered and visually checked. The appended proposal was not rendered or inspected.
- The original proposal file remains byte-for-byte unchanged. Its appended page content streams are identical to the source.
- New PDF metadata contains the title, author, and subject with blank creator/producer fields. Notebook metadata contains only the Python kernel and language version. The protected disclosure remains intentional document content.
- Git preserves provenance JSON byte for byte so checkout line-ending conversion cannot invalidate the recorded hashes.

The working code and output hashes in `results/frozen_choices.json` and `results/test_run.json` identify the executed experiment. The source package excludes credentials, raw data, model caches, temporary checks, and Git internals.
