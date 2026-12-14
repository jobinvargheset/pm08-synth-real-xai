# How to rerun the experiment on Kaggle (CPU only)

`pm08_kaggle.ipynb` is built from `code/pm08.py` by `make_notebook.py`. Rebuild it after editing the script.

1. Kaggle: New Notebook, then File > Import Notebook and choose `pm08_kaggle.ipynb`.
2. Accelerator: **None**. Internet: **On**. Add no datasets: the notebook downloads the three UCI files and checks each SHA-256.
3. Save Version > Save & Run All.

The run of record had 1,080 jobs = (10 tasks + 5 real tasks with six features) x 12 repetitions x 6 models. It used 13.1 CPU-hours, about 3 h 50 min on four processes, and no job failed.

If a session ends early, add the notebook's own output as an input and run it again. Finished jobs are copied and skipped.

The prepare step should print:
- AI4I: 10,000 rows, 120 tool episodes, positives 339 / 115 / 95 / 98 / 46.
- Hydraulic rig: 2,205 cycles, 194 setting episodes, positives cooler 732, valve 360, pump 492, accumulator 808.
- MetroPT-3: 1,516,948 raw rows, 25,256 windows, 546 positives.

A quick test of the whole pipeline on any machine: set `PM08_SMOKE=1`. Its numbers are meaningless.
