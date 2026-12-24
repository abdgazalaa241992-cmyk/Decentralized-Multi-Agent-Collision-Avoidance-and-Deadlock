"""
Sensitivity of the "RSVC + noise" baseline to its two parameters: the standard
deviation of the perturbation and the time for which one random draw is kept
(1 step, or 30 steps = 1 s). Same scenario and seeds as montecarlo.py.

Usage (from this folder):  python noise_study.py [--workers 6]
                           python noise_study.py --table-only   (no simulation)
Writes results/noise_study.csv, results/noise_study_summary.csv and
results/noise_table.tex (which also needs results/mc.csv for the proposed method)
"""
import argparse, csv
from multiprocessing import Pool
import pandas as pd
from run_trial import run_trial

FIELDS = ["std", "hold", "N", "seed", "success", "reached_all", "collision_steps",
          "d_min", "T_goal", "path_ratio", "steps"]


def job(a):
    std, hold, N, seed = a
    r = run_trial("noise", N, seed=seed, params={"NOISE_STD": std, "NOISE_HOLD": hold})
    return dict(std=std, hold=hold, N=N, seed=seed, **{k: r[k] for k in FIELDS[4:]})



def write_table():
    a = pd.read_csv("results/noise_study.csv")
    m = pd.read_csv("results/mc.csv")
    Ns = [4, 6, 8, 10, 12]

    def row(name, d):
        d = d[d.N.isin(Ns)]
        succ = [f"{100 * d[d.N == n].success.mean():.0f}" for n in Ns]
        q = d[(d.N == 10) & d.success]
        T = "--" if q.empty else f"{q.T_goal.mean():.1f}"
        path = "--" if q.empty else f"{q.path_ratio.mean():.2f}"
        warn = f"{100 * (d[d.N == 10].collision_steps > 0).mean():.0f}"
        return f"{name} & " + " & ".join(succ + [T, path, warn]) + f" & {(d.d_min <= 0.11).sum()} \\\\"

    L = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{\textbf{Success (\%) for $N=$}} & \multicolumn{3}{c}{$N=10$} & \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
         r"\textbf{Setting} & 4 & 6 & 8 & 10 & 12 & $T_{\mathrm{goal}}$ (s) & \textbf{Path} & "
         r"\textbf{Warn.\ (\%)} & \textbf{Contacts} \\", r"\midrule"]
    for hold, txt in ((1, "every step"), (30, "every $1$~s")):
        for s in (0.1, 0.2, 0.3):
            L.append(row(f"$\\sigma={s}$~m/s, {txt}", a[(a["std"] == s) & (a.hold == hold)]))
        L.append(r"\midrule")
    L += [row(r"\textbf{Proposed}", m[m.method == "proposed"]), r"\bottomrule", r"\end{tabular}"]
    with open("results/noise_table.tex", "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    if a.table_only:
        write_table()
        raise SystemExit
    jobs = [(s, h, N, k) for N in [12, 10, 8, 6, 4, 2] for h in [1, 30] for s in [0.1, 0.2, 0.3]
            for k in range(1, a.trials + 1)]
    rows = []
    with open("results/noise_study.csv", "w", newline="") as f, Pool(a.workers) as p:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for i, r in enumerate(p.imap_unordered(job, jobs), 1):
            rows.append(r); w.writerow(r); f.flush()
            if i % 60 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    d = pd.DataFrame(rows)
    d["contact"] = d.d_min <= 0.11
    d["warn"] = d.collision_steps > 0
    ok = d[d.success].groupby(["std", "hold", "N"]).agg(T_goal=("T_goal", "mean"), path_ratio=("path_ratio", "mean"))
    out = d.groupby(["std", "hold", "N"]).agg(
        success=("success", lambda x: 100 * x.mean()), reached=("reached_all", lambda x: 100 * x.mean()),
        contact=("contact", lambda x: 100 * x.mean()), warn=("warn", lambda x: 100 * x.mean()),
        d_min=("d_min", "min")).join(ok)
    out.round(3).to_csv("results/noise_study_summary.csv")
    print(out.round(2).to_string())
    write_table()
