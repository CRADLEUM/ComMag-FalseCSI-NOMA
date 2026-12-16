# False-CSI Attacks in Power-Domain NOMA: Simulation Code

Simulation code and results for the article

> S. Jafarli, A. Ebrahim, and S. Uludag, "False-CSI Attacks in Power-Domain NOMA: When Do They Harm Legitimate Users?" submitted to *IEEE Communications Magazine*.

The two-user model follows our workshop paper, cited as [15] in the article and in the code comments:

> S. Jafarli, A. Ebrahim, and S. Uludag, "Bounding False-CSI Damage in NOMA-Enabled CPS," in *Proc. IEEE CCNC Workshop STP-CPS*, Jan. 2027 (to appear).

## What is simulated

The setting is a downlink power-domain NOMA system. The base station takes every decision from the channel gains that the users report: pairing, SIC role, power split and rate. Decoding is judged on the actual SINR. One user falsifies its report in one of six cases:

| | Order preserved (A) | Boundary (B) | Order reversed (C) |
|---|---|---|---|
| **1: Strong user under-reports** | 1A | 1B | 1C |
| **2: Weak user over-reports** | 2A | 2B | 2C |

Each case is compared with truthful reporting and with matched OMA. The comparison covers three power policies: fixed shares, FTPA, and a QoS-aware allocator that falls back to OMA. It covers rates adapted from the reports or fixed targets, and runs with and without outer-loop link adaptation (OLLA). The multi-user runs add per-slot re-pairing, static pairing and proportional-fair scheduling.

Main settings:
- **Two-user geometry:** users at 30 m and 90 m, path-loss exponent 3, Rayleigh fading, 25 dB average SNR at the far user.
- **SIC:** residual interference of 1% of the cancelled stream's power.
- **Power policies:** fixed shares give 0.25 to the SIC-role user. FTPA uses decay factor 0.6, with the direct-role share limited to 0.55–0.95.
- **Fixed target rates:** 2.5 and 0.5 bit/s/Hz.
- **OLLA:** +0.056 dB per ACK and −0.5 dB per NACK, for a 10% BLER target, with offsets bounded to ±30 dB.
- **Multi-user runs:** 4–64 users placed 20–150 m from the BS, 100 drops of 2000 slots after a 500-slot warm-up, and 1 dB of honest report error.

## Requirements

All scripts need Python 3 with NumPy. In addition, `independent_check_closed_form.py` needs SciPy, and the figure scripts need Matplotlib.

The code was tested with Python 3.14.4, NumPy 2.3.5, SciPy 1.16.3 and Matplotlib 3.10.7.

```
pip install -r requirements.txt
```

## Scripts and where their results appear

All scripts are in `sim/`. Each writes its results next to itself, and every saved result is included in this repository. Seeds are fixed, so a rerun reproduces the saved files.

| Script | What it computes | Used in the article | Output |
|---|---|---|---|
| `six_case_study.py` | Two-user six-case study: outage, throughput, power shares, matched OMA (under a minute) | Sec. IV-A, Table III, Fig. 3(a) | `results_six_case.json`, `.txt` |
| `six_case_precision.py` | The fixed-target outages rerun with 10<sup>7</sup> realizations (about 6 min) | Table III, outage column | `results_six_case_precision.txt` |
| `independent_check_closed_form.py` | Closed-form outages and a fresh Monte Carlo run, written from the model description without the simulator's code | Check of Table III | stdout, saved as `results_independent_check.txt` |
| `multiuser_study.py` | 4–64 users under three schedulers, with and without OLLA (a few minutes) | Secs. IV-B and IV-C, Fig. 3(b) | `results_multiuser.json`, `.txt` |
| `oma_olla_study.py` | OLLA in matched OMA vs. NOMA, and a correction that reaches every decision (about 15 min) | Sec. IV-C, Fig. 3(c) | `results_oma_olla.json`, `.txt` |
| `eaves_2c.py` | How often the attacker in case 2C decodes its partner's stream | Sec. V, conclusion | stdout, saved as `results_eaves_2c.txt` |
| `offset_bound_sens.py` | Attacker gains with OLLA offsets bounded to ±30 and ±12 dB | Sec. IV-C | `results_offset_bound_sens.json`, `.txt` |
| `offset_bound_tight.py` | The same with ±6 and ±3 dB bounds (about 2 min) | Sec. V (±6 dB); ±3 dB supplementary | `results_offset_bound_tight.txt` |
| `review_checks.py` | Sensitivity checks: residual SIC, static pairing, a targeted victim, offset bounds in case 2C | Secs. IV-A, IV-B, V | stdout, saved as `results_review_checks.txt` |
| `independent_check_c2.py` | A separate re-derivation of two multi-user results | Check of Sec. IV-B/C | stdout |
| `detection_study.py` | Detection by the OLLA offset vs. the damage that evades it (about 10 min) | Supplementary, not in the article | `results_detection.json`, `.txt` |
| `fig_eval_commag.py` | Draws Fig. 3 from the saved results; uses `fig4d_oma_contrast.py` for panel (c) | Fig. 3 | `fig3_eval_commag.pdf`, `.png` |

Example:

```
cd sim
python3 six_case_study.py
python3 fig_eval_commag.py
```

In the code, *C1* labels the two-user study (`six_case_study.py`) and *C2* the multi-user study (`multiuser_study.py`). Case labels (1A–2C) and section, table and figure numbers refer to the article.
