"""Three endpoint decisions and sampled, fail-to-pass threshold brackets."""
import json
from pathlib import Path
import numpy as np

from ..basis.library import ELECTRODES, NERVES
from .solver import simulate_nerve


class Study:
    def __init__(self, basis, prescription, diameter, beat, site_file):
        with Path(prescription).open(encoding="utf-8-sig") as f:
            record = json.load(f)
        self.target = record["target"]
        if self.target not in NERVES or list(ELECTRODES) != record["electrodes"]:
            raise ValueError("Wrong target name or contact order")
        self.diameter = diameter
        self.beat = beat
        self.basis = basis
        voltage = basis.voltages(record["currents_A"])
        self.phi = {name: voltage @ n.potential for name, n in basis.nerves.items()}
        self.anchors = {} if site_file is None else json.loads(Path(site_file).read_text(encoding="utf-8-sig"))
        if (diameter != 12 or site_file is not None) and set(self.anchors) != set(NERVES):
            raise ValueError("Physical reference sites are required for all three nerves")

    def evaluate(self, alpha, directory, save_vm=False):
        results = {}
        for name in NERVES:
            results[name] = simulate_nerve(self.basis.nerves[name], self.phi[name], name, alpha,
                                           self.diameter, self.beat, directory, anchors=self.anchors.get(name),
                                           save_vm=save_vm)
        other = [results[n]["arrival"] for n in NERVES if n != self.target]
        b = {"PASS": True, "FAIL": False, "REVIEW": None}[results[self.target]["five"]]
        n = True if True in other else (None if None in other else False)
        signs = dict(A=results[self.target]["first"], B=b, N=n)
        description = dict(target=self.target, alpha=alpha, diameter_um=self.diameter,
                           difference_Hz=self.beat, endpoints=signs, nerves=results)
        (directory/"response.json").write_text(json.dumps(description, indent=2, allow_nan=False), encoding="utf8")
        sites = {n: row["distal_s_m"] for n, row in results.items()}
        (directory/"distal_sites_m.json").write_text(json.dumps(sites, indent=2), encoding="utf8")
        return signs


def boundary(values, key, tolerance):
    rows = sorted((a, signs[key]) for a, signs in values.items())
    passed = [a for a, sign in rows if sign is True]
    if not passed:
        return dict(status="no_pass_sampled", lowest_pass=None)
    high = passed[0]
    negative = [a for a, sign in rows if a < high and sign is False]
    if not negative:
        return dict(status="no_lower_fail", lowest_pass=high)
    low = negative[-1]
    review = [a for a, sign in rows if low < a < high and sign is None]
    status = "review_in_bracket" if review else "bracketed" if (high-low)/high <= tolerance else "open"
    return dict(status=status, lower_fail=low, lowest_pass=high, review=review,
                later_failures=[a for a, sign in rows if a > high and sign is False])


def scan(study, grid, tolerance, destination):
    if not grid or not np.isfinite(grid).all() or min(grid) < 0 or not 0 < tolerance < 1:
        raise ValueError("Supply nonnegative finite amplitudes and a relative tolerance in (0,1)")
    samples = {}
    def trial(alpha):
        trial_dir = destination/("alpha_" + alpha.hex())
        trial_dir.mkdir()
        samples[alpha] = study.evaluate(alpha, trial_dir)
    for a in sorted(set(grid)):
        trial(a)
    while True:
        previous_count = len(samples)
        for key in ("A", "B", "N"):
            bounds = boundary(samples, key, tolerance)
            if bounds["status"] != "open":
                continue
            mid = (bounds["lower_fail"] + bounds["lowest_pass"])/2
            if mid not in samples:
                trial(mid)
        if len(samples) == previous_count:
            break
    result = {key: boundary(samples, key, tolerance) for key in ("A", "B", "N")}
    result["relative_tolerance"] = tolerance
    result["samples"] = [dict(alpha=a, **samples[a]) for a in sorted(samples)]
    (destination/"thresholds.json").write_text(json.dumps(result, indent=2), encoding="utf8")
