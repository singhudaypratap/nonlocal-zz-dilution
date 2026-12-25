# Implementing weak non-local ZZ rotations with a noisy Bell pair

Code and data for the paper *Implementing weak non-local ZZ rotations with a noisy Bell pair*.

The paper studies quasi-probability (QPD) implementations of U(θ) = exp(−iθ Z⊗Z) between two processors that share
one noisy Bell-diagonal pair and can use local operations and classical communication. It gives a PPT lower bound
on the sampling overhead γ, an achievable protocol (rotation dilution) with a closed form for Bell-diagonal pairs, and a
simulation study with noisy local gates and readout. All results are numerical simulation; no hardware data are used.

## Correction to the PPT bound

The first version of the bound (`noisy_cut.py`, `results/exp2_ppt_sdp_440.jsonl`) required each of the two signed maps to be
proportional to a trace-preserving map. That excludes protocols that attach a sign to a measurement outcome, so the
values were up to 0.9 % too high to be a valid lower bound. The paper now uses `ppt_reduced.py` and
`results/ppt_signed_440.jsonl`. The column `gamma_ppt` of `final_table_ideal.csv` now holds the corrected values.

## Layout

| file | what it does |
|---|---|
| `paper_checks.py` | checks Propositions 2 and 5 and Theorems 3 and 4, prints the statistics quoted in the paper, redraws the data figures |
| `ppt_reduced.py`, `run_ppt_signed.py` | PPT lower bound, symmetry-reduced SDP, and the 440-point grid (`results/ppt_signed_440.jsonl`) |
| `ppt_certified.py`, `run_ppt_certificates.py` | the same program with primal and dual objectives and residuals (`results/ppt_certificates.jsonl`) |
| `noisy_grid_check.py` | noisy cases of Sec. 7 with 361, 1441 and 5761 angles, and the joint cut with readout errors (`results/noisy_grid_convergence.csv`) |
| `independent_check.py` | second implementation, written from the equations only; output in `results/independent_check.txt` |
| `joint_cut_check.py` | joint cut with one ancilla per processor, checked by simulation |
| `reduced_lp.py` | linear program over the protocol family in the 6-dimensional algebra |
| `protocol_noisy.py` | the same with depolarizing two-qubit gates (p2) and readout flips (pm) |
| `run_exp4_reduced.py` | family optimum with 1441 teleported angles, four pair models |
| `check_phi_grid.py` | noisy grid with 1441 teleported angles (`results/exp5_grid1441.jsonl`) |
| `core.py`, `protocol_lp.py`, `run_exp3_locc.py` | channels and transfer matrices; full LP as a cross-check |
| `noisy_cut.py`, `exp2_ppt_grid.py`, `run_exp2_server.py`, `make_figs.py`, `analyze_final.py`, `run_exp5_noisy.py`, `exp1_crossover.py`, `fig1_crossover.py`, `fig3.py` | first version, kept for reference |
| `test_*.py` | regression and sanity tests |

New tables in `results/`: `small_angle_exponents.csv` (Fig. 2b), `bias_exponents_F0.90.csv` (Fig. 2c),
`single_error_family.csv` (pairs with one error type, all orientations), `noisy_fixed_angle.csv` (fixed total angle with local noise),
`grid_convergence.csv` (361 to 5761 teleported angles), `slope_stability.csv` (small-angle slopes at several angles).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python test_core.py && python test_protocol.py
```

## Reproducing

The manuscript cites the commit of this repository that corresponds to it. All commands below were run from a fresh clone with the pinned
package versions (Python 3.13, two CPU cores). No GPU is needed.

| command | checks | time |
|---|---|---|
| `python paper_checks.py results` | Propositions 2 and 5, Theorems 3 and 4, statistics quoted in the text, data figures | 10 s |
| `python independent_check.py` | Tables 1 and 2 and the PPT bound with a second implementation | 20 s |
| `python joint_cut_check.py` | joint cut with one ancilla per processor, with and without readout errors | 1 s |
| `python noisy_grid_check.py out.csv` | noisy optimum with up to 5761 angles, readout-corrected joint cut | 3 min |
| `python run_ppt_certificates.py out.jsonl 2` | SDP with primal and dual objectives, 180 points | 10 min |
| `python run_ppt_signed.py out.jsonl 2` | PPT bound, all 440 points | 30 min |
| `python check_phi_grid.py run --points 1441 --workers 6 --out out.jsonl` | full noisy grid; about 3 GB of memory per worker | hours |

The two SDP grids and the full noisy grid were not repeated for the clean-clone test. Two of their points were.

## License

MIT. See `LICENSE` and `CITATION.cff`.
