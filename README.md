# Non-local ZZ rotations over one noisy Bell pair

Code and data for the paper *Non-local ZZ rotations over one noisy Bell pair: a PPT bound and rotation dilution*.

The paper studies quasi-probability (QPD) implementations of U(θ) = exp(−iθ Z⊗Z) between two processors that share
one noisy Bell-diagonal pair and can use local operations and classical communication. It gives a PPT lower bound
on the sampling overhead γ, an achievable protocol (rotation dilution) with a closed form for Werner pairs, and a
simulation study with noisy local gates and readout. All results are numerical simulation; no hardware data are used.

## Layout

| file | what it does | paper |
|---|---|---|
| `core.py` | states, channels, PTMs, optimal cut and telegate overheads, diamond norm | all |
| `noisy_cut.py` | PPT lower bound: SDP over two 64×64 Choi matrices (`gamma_ppt`) | Sec. 4, App. A.1 |
| `protocol_lp.py` | achievable LOCC upper bound with one pair use (full LP) | Sec. 5, App. A.3 |
| `reduced_lp.py` | the same LP in the 6-dimensional reduced algebra; rotation dilution | Sec. 5–7, App. A.2 |
| `protocol_noisy.py` | achievable γ with depolarizing 2q gates (p₂) and readout flips (p_m) | Sec. 8 |
| `exp1_crossover.py`, `fig1_crossover.py` | telegate vs cut crossover (supporting check) | — |
| `exp2_ppt_grid.py`, `run_exp2_server.py` | PPT bound on the (θ, F) grid; raw output `results/exp2_ppt_sdp_440.jsonl` | Sec. 4 |
| `run_exp3_locc.py`, `fig3.py` | full LOCC LP on the same grid (cross-check of the reduced LP) | App. A.3 |
| `run_exp4_reduced.py` | reduced LP, 1,441 teleport angles, four pair models; output `results/exp4_*.json` | Sec. 6–7 |
| `run_exp5_noisy.py` | 600-point noisy-hardware grid, 49 teleport angles | Sec. 8 |
| `check_phi_grid.py` | repeats Sec. 8 with 1,441 teleport angles and compares; output `results/exp5_grid1441.jsonl` | Sec. 9 |
| `analyze_final.py` | builds `results/final_table_*.csv` and the summary numbers | Sec. 6–8 |
| `make_figs.py` | Figs. 2 and 3 from the CSV tables | Figs. 2–3 |
| `test_*.py` | regression and sanity tests | — |

`results/` holds the tables the figures and the text are built from. `exp4_reduced_werner361.json` is an earlier 361-angle run kept for reference; the paper uses the 1,441-angle files. `figures/` holds the published figures.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python test_core.py && python test_protocol.py
```

## Reproducing

```bash
python make_figs.py results                     # Figs. 2 and 3, prints the medians quoted in Sec. VII–VIII
python run_exp5_noisy.py --workers 8 --out results/exp5_noisy.jsonl
python check_phi_grid.py run --points 1441 --workers 6 --out results/exp5_grid1441.jsonl
python check_phi_grid.py compare --dense results/exp5_grid1441.jsonl --coarse results/final_table_noisy.csv
```

The SDP and LP runs are CPU-bound; a GPU is not used. The PPT grid (`run_exp2_server.py`) needs a few GB of memory
per worker with Clarabel. The 1441-angle check needs about 3 GB per worker and roughly 5–6 minutes per point
on one core.

## License

MIT. See `LICENSE` and `CITATION.cff`.
