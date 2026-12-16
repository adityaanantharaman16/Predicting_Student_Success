# CS4100 Student Success Prediction

The Phase 1 implementation is in `student_project/student_project.py`. The Phase 2
experiments use all 395 rows of `datasets/student-mat.csv` with seed 42.
A positive label means G3 < 10. The models exclude G1, G2, G3 and the target.

## Reproduce the report

Extract the ZIP and run these commands in the directory containing this README.
Use a clean Python 3.11 environment. The reported run used Python 3.11.16.

```sh
python -m pip install -r requirements.txt numpy==2.4.6 pandas==3.1.2 scipy==1.17.1 scikit-learn==1.9.1 pytest==9.2.0
python -m pytest -q tests/test_phase_1.py
python -m phase2.baseline_experiments
python -m phase2.extensions
python -m phase2.online_learning
python -m phase2.report_results
```

Each experiment creates or replaces its CSVs in the corresponding subdirectory of
`results/`. The last command reads those predictions and prints the additional
comparisons in the report. It also checks the effect of changing labels starting
at arrival 101.

| Output | Report |
| --- | --- |
| `baseline/` | Shared validation folds and Table 1 |
| `extensions/` | Feature rankings, held-out scores, and timings for Figures 1–3 and Tables 2–6 |
| `online/` | Arrival scores and cumulative checkpoints for Figure 6 and Tables 7–8 |
| `phase2.report_results` | Paired changes in Table 9, top 130, separate arrival blocks and error counts |

Figures 4 and 5 illustrate the training and prediction order in
`phase2/extensions.py` and `phase2/online_learning.py`. Each repeat pools
held-out predictions for 395 students. Each stream scores 316 arrivals after 79
initial examples. Scores strictly above 0.50 count as positive.

Wall-clock times vary with hardware and system load. The extension run measures
fresh times. To recover Table 3, the last command takes medians of the original
100 measurements in `phase2/report_timings.csv` (25 folds × 4 configurations).
This file is independent of model training and is never overwritten by a run.

## Course instructions

- [Phase 1](docs/Phase1_Instructions.md) and [FAQs](docs/Phase1_FAQs.md)
- [CS4100 Phase 2](docs/CS4100%20Phase%202%20Instructions.md)
