# Software and execution

The recorded numerical experiment used Python 3.13.7, NumPy 2.2.6, SciPy 1.16.1, pandas 2.3.2, Matplotlib 3.10.5, and threadpoolctl 3.6.0. Notebook execution used nbformat 5.10.4, nbclient 0.10.2, and ipykernel 6.30.1. The numerical runs used one BLAS thread.

Python was chosen because the model can be expressed through ordinary arrays, small linear solves, tables, and plots. No recommendation framework, paid API, or external prediction service is needed.

The interface is file based: MovieLens ZIP input -> pandas tables and NumPy arrays -> fitted local NPZ models -> CSV/JSON metrics -> notebook and PDF. The CLI separates validation from testing. The notebook calls the same source modules and verifies their fingerprints instead of maintaining another implementation.

The PDF uses ReportLab and pypdf. The builder copies the original proposal as an opaque appendix and verifies unchanged page content streams; it does not extract or rewrite the protected statement.

Python source uses LF line endings. JSON provenance is preserved byte for byte in Git because its exact bytes are used in the verification hashes. No credentials, raw MovieLens archive, local environment, or cached model files are included in the source package.
