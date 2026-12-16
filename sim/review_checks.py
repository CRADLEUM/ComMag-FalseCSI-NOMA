#!/usr/bin/env python3
# review_checks.py -- sensitivity checks made during the revision. It only
# patches the project's own routines (six_case_study, multiuser_study,
# oma_olla_study, eaves_2c) in memory; no source file is changed.
# Run:  python3 review_checks.py   (or give the directory of these scripts)
# Output: stdout, saved as results_review_checks.txt. Numbers used in the
# article: residual-SIC dependence of 1A/1B (Sec. IV-A), static pairing
# direct-partner loss, reassignment and truthful-warm-up control (Sec. IV-B),
# targeting tail (Sec. IV-B), OLLA offset-bound sensitivity of 2C (Sec. V).
"""Reproduce the revision's sensitivity checks, read-only.

From any folder:
  python3 review_checks.py
Or specify the directory that holds multiuser_study.py:
  python3 review_checks.py "/path/to/sim"
Python 3.14.4 and NumPy 2.3.5 were used. Only the authors'
existing simulation routines are called. The script prints aggregates to stdout.
Do not run on an untrusted project. These checks are sensitivity analyses, not
field measurements or independent replications in a different physical model.
"""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
import runpy
import json
import numpy as np

sys.dont_write_bytecode = True

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("simulation_dir", type=Path, nargs="?",
                    default=Path(__file__).resolve().parent)
    path = ap.parse_args().simulation_dir.resolve()
    if not (path / "multiuser_study.py").is_file():
        ap.error("Supply the directory containing multiuser_study.py.")
    sys.path.insert(0, str(path))
    import multiuser_study as m
    import six_case_study as c
    import oma_olla_study as om
    print(f"Python {sys.version.split()[0]} NumPy {np.__version__} seeds {c.SEED}, {m.SEED}")
    print("Rates and changes printed in percent unless specified.")

    # Recalculate the low-point table, then check the six outcomes and the denominator.
    out = c.evaluate()
    rows = out['results']
    print("Pair draws kept", round(out["valid_fraction"] * out["n_samples"]), "/", out["n_samples"])
    for label in c.CASES[1:]:
        print("Case", label, "victim throughput change, fixed / FTPA / QoS",
              [round(rows[f"adaptive|{p}|{label}"]["victim_thr_change_pct"], 3)
               for p in ("fixed", "ftpa", "qos")], "QoS outage with fixed targets",
              round(100 * rows[f"fixed|qos|{label}"]["victim_outage"], 5))
    print("Truthful sum bit/s/Hz, fixed / FTPA / QoS / OMA",
          [round(rows[f"adaptive|{p}|T"]["sum_throughput"], 4)
           for p in ("fixed", "ftpa", "qos", "oma")])

    # Keep the same draws. Use each residual interference factor consistently
    # for reported-rate selection and physical decoding, changing no other input.
    g = c.channel_samples()
    g = g[g[:, 0] > g[:, 1]]
    for residual in (0., .001, .01):
        with patch.object(c, "EPS", residual):
            throughputs = {}
            for case in ("T", "1A", "1B"):
                dec = c.decide("ftpa","adaptive", c.reports(g, case),
                               out["rates"], out["snr_db"], out["oma_near_fraction"])
                ok, _ = c.outcome(dec, g, out["snr_db"])
                throughputs[case] = (ok * dec["R"]).mean(axis=0)
            print("Residual", residual, "truthful sum bit/s/Hz",
                  round(throughputs["T"].sum(), 5), "1A then 1B [reporter, partner]",
                  [np.round(100*(throughputs[k]/throughputs["T"]-1),5).tolist()
                   for k in ("1A", "1B")])

    # Maintain the identical random stream. In the delayed-onset control only,
    # both arms run on the same truthful reports until measurement starts.
    original = m.arm_step
    def steady_state_pairing(n, **opts):
        first_gh = None
        def step(arm, gh, g, t, sched, mode, policy):
            nonlocal first_gh
            if t < m.WARMUP:
                if first_gh is None:
                    first_gh = gh.copy()  # simulate() advances the reference arm first
                else:
                    gh, first_gh = first_gh, None
            return original(arm, gh, g, t, sched, mode, policy)
        with patch.object(m, "arm_step", step):
            return m.simulate(n, 'static', **opts)

    grid = [(16, "static", {}), (64, "static", dict(corr=.999)),
            (16, "repair", {}), (64, "static", dict(n_att=8)),
            (64, "repair", dict(n_att=8)), (16, "repair", dict(target="oracle"))]
    for n, sched, opts in grid:
        for delayed in ([False, True] if sched == "static" and "n_att" not in opts else [False]):
            s = (steady_state_pairing(n, **opts) if delayed else m.simulate(n, sched, **opts))
            honest = ~s["is_att"]
            before, after = s["thr"]
            assert np.all(before > 0)
            loss = 100 * (1 - after / before)
            maxima = np.where(honest, loss, -np.inf).max(axis=1)
            direct = honest & (s["with_att"] > 0)
            harmed = honest & (loss >= 5)
            print(n, sched, opts, "truthful warm-up" if delayed else "as archived", flush=True)
            print("  Per-drop maximum loss, mean/p90/max", np.round(
                [maxima.mean(), np.percentile(maxima, 90), maxima.max()], 5))
            print("  User-drop losses >=5%, all / never directly paired",
                  harmed.sum(), (harmed & ~direct).sum())
            print("  Mean reporter gain", round(100*m.summarize(s)["attacker_gain"], 5))
            if sched == "static" and "n_att" not in opts:
                assert (direct.sum(axis=1)==1).all()
                print("  Mean loss of the directly paired user", round(loss[direct].mean(), 5))
            if "target" in opts:
                z = loss[np.arange(len(loss)), s["vic"]]
                print("  Chosen user mean / median / p90 loss", np.round(
                    [z.mean(), np.median(z), np.percentile(z,90)], 5))
                print("  Chosen user >=5%, >=10%, drops", (z>=5).sum(), (z>=10).sum(), len(z))

    # Keep each arm's original reports and controller updates for all 2,500
    # slots. At the two points when the supplied static scheduler forms its
    # pair list, reuse the reference ordering, leaving per-slot roles intact.
    def common_pairs(n, **opts):
        reference_order = None
        def step(arm, gh, g, t, sched, mode, policy):
            nonlocal reference_order
            if t not in (0, m.WARMUP-1):
                return original(arm, gh, g, t, sched, mode, policy)
            if reference_order is None:
                result = original(arm, gh, g, t, sched, mode, policy)
                a, b = arm.pairs
                reference_order = np.concatenate((a, b[:, ::-1]), axis=1)
                return result
            # In the static branch only the pairing operation calls argsort.
            with patch.object(m.np, 'argsort', return_value=reference_order) as sorter:
                result = original(arm, gh, g, t, sched, mode, policy)
                assert sorter.call_count == 1
            reference_order = None
            return result
        with patch.object(m, "arm_step", step):
            return m.simulate(n, 'static', **opts)

    for n, opts in ((16, {}), (64, dict(corr=.999))):
        s = common_pairs(n, **opts)
        before, after = s["thr"]
        direct = (s["with_att"] > 0) & ~s["is_att"]
        others = ~direct & ~s["is_att"]
        assert (direct.sum(axis=1) == 1).all()
        print("Maximum absolute change for users outside final pair (%)", round(100*np.max(np.abs(1-after[others]/before[others])),6))
        losses = 100*(1-after[direct]/before[direct])
        print(n, "common static pairs with original controller exposure",
              "direct partner loss / mean maximum loss / reporter gain / percent layouts >=5%",
              np.round([losses.mean(),m.summarize(s)["max_loss"]*100,
                        100*m.summarize(s)["attacker_gain"],100*(losses>=5).mean()],5))

    # The unmodified comparison contains an additional control for the allocator.
    for policy, bias in [("ftpa", -12.), ("fixed", 6.)]:
        for acc in ("oma", "noma", "noma_corr"):
            x = om.simulate_x("repair", "olla", policy, bias, acc)
            a, b = (y[x["is_att"]] for y in x["thr"])
            gain = 100 * (b/a - 1)
            print(policy, bias, acc, "mean / SE / pooled gain", np.round(
                [gain.mean(), gain.std(ddof=1)/np.sqrt(len(gain)), 100*(b.sum()/a.sum()-1)], 5),
                "positive drops", (gain>0).sum(), flush=True)

    # The supplied 2C file runs its own baseline grid on load and only prints.
    # Reuse its run() without editing source files. The only sensitivity parameter
    # changed is the range of the controller's offset, within this Python process.
    print("Archived model, two-user 2C calculation", flush=True)
    with patch.object(sys, 'argv', ['eaves_2c.py', str(path)]):
        run = runpy.run_path(str(path/'eaves_2c.py'))['run']
    for bound in (12., 6.):
        with patch.object(m, "OFFSET_LIM", (-bound, bound)):
            for policy in ("fixed", "ftpa"):
                r = run(policy, "olla")
                print("Offset limit +/-", bound, json.dumps(r, default=float), flush=True)

if __name__ == "__main__":
    main()
