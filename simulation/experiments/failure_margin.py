"""
Geometry of the failed Monte Carlo trials of the proposed method.

Repeats the five failed trials with the same seeds and prints, for every robot
that has not reached its goal, the bearings of its active neighbours relative
to the goal direction (deg, counter-clockwise positive) in the final
configuration. Usage (from this folder):  python failure_margin.py
"""
from multiprocessing import Pool
import numpy as np
from run_trial import run_trial, GOAL_TOL
from rsvc_agent import DEFAULT_PARAMS

FAILED = [(10, 17), (12, 5), (12, 16), (12, 20), (12, 26)]      # (N, seed)


def job(a):
    N, seed = a
    r = run_trial("proposed", N, seed=seed)
    ang = 2 * np.pi * np.arange(N) / N
    G = -0.8 * np.c_[np.cos(ang), np.sin(ang)]
    P = r["traj"][-1]
    out = []
    for i in range(N):
        e = G[i] - P[i]
        if np.linalg.norm(e) <= GOAL_TOL:
            continue
        rel = []
        for j in range(N):
            v = P[j] - P[i]
            if j != i and np.linalg.norm(v) <= DEFAULT_PARAMS["SENSING_RADIUS"]:
                b = np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(e[1], e[0]))
                rel.append((b + 180) % 360 - 180)
        out.append((i + 1, sorted(np.round(rel, 1).tolist())))
    return N, seed, r["success"], out


if __name__ == "__main__":
    stuck = above = 0
    with Pool(5) as p:
        for N, seed, ok, out in p.imap(job, FAILED):
            print(f"N={N} seed={seed} success={ok}")
            for robot, rel in out:
                stuck += 1
                above += bool(rel) and max(rel) > 90
                print("   robot", robot, rel)
    print(f"{above} of {stuck} stuck robots have a margin above 90 deg")
