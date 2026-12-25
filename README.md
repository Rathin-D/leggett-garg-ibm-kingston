# Leggett–Garg experiments on IBM Kingston

Data and code for the superconducting-qubit measurements reported in *Exact operator bounds on Leggett–Garg violations* by Rathindra Nath Das, Arnab Kundu, and Nemai Chandra Sarkar.

Both experiments used physical qubit 117 on IBM Kingston, 8,000 shots per circuit, and two programmed 20 ns idle intervals. Each circuit started in the plus eigenstate of X. Bit zero denotes the outcome +1. The analysis averages the product of all recorded signs in each circuit. The product is unchanged if the bit order is reversed.

| Experiment | IBM job ID | Circuits | Largest LG combination | LG minimum negativity | Minimum including X |
| --- | --- | ---: | ---: | ---: | ---: |
| Precession, 60-degree X rotation per interval | dcmrrb4s3rfc73bfo3mg | 3 | 1.47175 ± 0.01688 | 0.11794 ± 0.00422 | |
| Idle evolution, additional X measurements | dcmrmp9kg2os73eprobg | 5 | 0.98725 | 0 | 0.30037 ± 0.00170 |

Uncertainties are counting standard errors. Preparation, gate and readout errors contribute additional experimental uncertainty.

## Reproduce the analysis

Install NumPy and run the offline analysis from the repository root.

```sh
python -m pip install -r requirements-analysis.txt
python analyze_counts.py
```

The script reads both count files, recomputes the measured averages and all four LG combinations, and evaluates the two negativity formulas. For the precession run it propagates the counting errors from the separate circuits to the violated LG combination. For the idle run it resamples the five outcome products independently with 100,000 bootstrap draws, using seed 100. The resulting 95% counting interval for the five-average minimum is [0.29704, 0.30371].

## Data and circuit code

- [Precession run](data/precession_lg.json) and [idle run](data/idle_incompatible.json) contain the complete outcome count tables for all eight circuits and the processed values printed by the runner.
- The [precession settings](data/precession_lg_submission.json) and [idle settings](data/idle_incompatible_submission.json) record the original run settings and circuit order. The precession circuits used a 1,380 ns idle delay at skipped readout slots followed by further operations. This is separate from the 20 ns programmed gaps.
- [Recomputed results](results.json) records the output of the offline analysis.
- [Circuit runner](run_ibm_lgi.py) constructs, transpiles and submits the circuits. Hardware submission requires IBM access and uses the account's allocation. The offline analysis uses the archived files.

The commands below specify the two protocols. Install the hardware dependencies with the following command.

```sh
python -m pip install -r requirements-hardware.txt
```

Each command displays the planned run. Add the option --submit to submit a hardware job after reviewing its estimate and confirming.

```sh
python run_ibm_lgi.py --lg-only --angle-deg 60 --shots 8000 --idle-ns 20 20 \
  --backend ibm_kingston --qubit 117

python run_ibm_lgi.py --shots 8000 --idle-ns 21.333 21.333 \
  --backend ibm_kingston --qubit 117
```

The idle command requested 21.333 ns per interval. The backend timing grid rounded this to the 20 ns recorded in the submission. A new run may use different calibration and timing. The archived counts and settings are the basis of the paper's reported results.
