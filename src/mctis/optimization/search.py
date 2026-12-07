"""NSGA-II over current shapes and carrier ratio, pooling all unique evaluations."""
import hashlib
import json
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from ..basis.library import ELECTRODES
from .front import _front, _knee
from .scoring import Scorer, decode


class Search(ElementwiseProblem):
    def __init__(self, scorer, capacity):
        super().__init__(n_var=17, n_obj=2, n_ieq_constr=1, xl=0., xu=1.)
        self.scorer = scorer
        self.index = {}
        self.genes = np.empty((capacity, 17))
        self.values = np.empty((capacity, 3))

    def _evaluate(self, x, out, *args, **kwargs):
        currents = decode(x)
        rounded = np.rint(currents/1e-12).astype(np.int64)
        key = hashlib.sha256(json.dumps(rounded.tolist(), separators=(",", ":")).encode()).digest()
        if key not in self.index:
            row = len(self.index)
            self.genes[row] = x
            self.values[row] = self.scorer.evaluate(currents)
            self.index[key] = row
        f1, f2, balance = self.values[self.index[key]]
        out["F"] = [f1, f2]
        out["G"] = [0.9 - balance if np.isfinite(f2) else 1.0]


def optimize(basis, target, seeds, population, generations, destination, *, boundary_control=False):
    if len(set(seeds)) != len(seeds) or not seeds or population < 4 or generations < 1:
        raise ValueError("Supply distinct seeds, population >= 4, and generations >= 1")
    problem = Search(Scorer(basis, target), len(seeds)*population*generations)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        initial = np.column_stack((rng.random((population, 16)), rng.random(population)))
        algorithm = NSGA2(pop_size=population, sampling=initial, crossover=SBX(prob=.9, eta=15),
                          mutation=PM(prob=.9, prob_var=1/17, eta=5))
        minimize(problem, algorithm, ("n_gen", generations), seed=seed, verbose=False)

    size = len(problem.index)
    f1, f2, balance = problem.values[:size].T
    keys = np.array([k.hex() for k in problem.index])
    rows = {"F1": f1, "F2": f2, "keys": keys}
    valid = np.isfinite(f1) & np.isfinite(f2)
    overall = _front(rows, valid)
    eligible = overall[(balance[overall] >= .9) & (f2[overall] < 1)]
    front = _front(rows, valid & (balance >= .9))[::-1]
    knee = _knee(rows, eligible)
    selected = {}
    if len(front):
        selected.update(min_F2=int(front[0]), max_T=int(front[-1]))
    if knee is not None:
        selected["knee"] = int(knee)
        xy = np.c_[-f1[front], f2[front]]
        spans = np.ptp(xy, axis=0)
        if np.all(spans > 0):
            i = list(front).index(knee)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy/spans, axis=0), axis=1))]
            selected["half_to_knee"] = int(front[np.argmin(abs(arc[:i+1] - arc[i]/2))])
            selected["half_from_knee"] = int(front[i + np.argmin(abs(arc[i:] - (arc[i]+arc[-1])/2))])
    distinct_on_front = len(set(selected.values()))
    if boundary_control:
        control = np.flatnonzero(valid & (balance >= .9) & (f2 > 1) & ~np.isin(np.arange(size), front))
        if len(control):
            selected["boundary_control"] = int(min(control, key=lambda i: (f2[i], f1[i], keys[i])))
    np.savez_compressed(destination/"front.npz", genes=problem.genes[front], F1=f1[front],
                        F2=f2[front], local_balance=balance[front], keys=keys[front])
    for role, row in selected.items():
        currents = decode(problem.genes[row])
        record = dict(target=target, role=role, key=str(keys[row]), F1=float(f1[row]),
                      F2=float(f2[row]), local_balance=float(balance[row]),
                      electrodes=list(ELECTRODES), currents_A=currents.tolist())
        (destination/(role+".json")).write_text(json.dumps(record, indent=2), encoding="utf8")
    summary = dict(target=target, population=population, generations=generations, seeds=seeds,
                   unique_evaluations=size, balanced_front_size=len(front), knee_candidates=len(eligible),
                   distinct_representatives=distinct_on_front, available_roles=list(selected))
    (destination/"search.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
