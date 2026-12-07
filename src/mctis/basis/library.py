"""Sample native LF port solutions and superpose complex fields along nerves."""
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .admittance import PORTS, matrix
from .geometry import pad_geometry, path_geometry

NERVES = ("median", "ulnar", "radial")
ELECTRODES = tuple(f"LF{r}-{i}" for r in (1, 2) for i in range(1, 9))


@dataclass
class Nerve:
    points: np.ndarray
    arc: np.ndarray
    field: np.ndarray      # (15 ports, samples, xyz), V/m per unit basis solve
    potential: np.ndarray  # (15 ports, samples), V per unit basis solve
    roi: np.ndarray        # physical arc-length bounds in m


@dataclass
class Basis:
    Y: np.ndarray
    nerves: dict

    def voltages(self, currents):
        currents = np.asarray(currents)
        if currents.shape != (2, 16) or not np.isfinite(currents).all():
            raise ValueError("Supply two rows of 16 finite peak contact currents in A")
        if np.any(np.abs(currents.sum(axis=1)) > 1e-12):
            raise ValueError("Each carrier must have zero net current")
        return np.linalg.solve(self.Y, currents[:, 1:].T).T

    def reconstruct(self, currents):
        volts = self.voltages(currents)
        return {name: (np.einsum("cp,pnv->cnv", volts, n.field), volts @ n.potential)
                for name, n in self.nerves.items()}


def load_basis(directory, roi_file=None):
    """Use the supplied per-nerve arc bounds, or the bounds saved with each path.

    Sampled paths from earlier versions may carry only arc bounds. They do
    not contain the conductive-layer geometry needed to recompute those bounds.
    """
    path = Path(directory)
    override = {} if roi_file is None else json.loads(Path(roi_file).read_text(encoding="utf-8-sig"))
    if roi_file is not None and set(override) != set(NERVES):
        raise ValueError("Supply ROI bounds for all three nerves")
    with np.load(path / "matrices.npz", allow_pickle=False) as archive:
        labels = list(archive["ports"].astype(str))
        if [label.removeprefix("LF") for label in labels] != PORTS:
            raise ValueError("Matrix port order must match LF1-2 through LF2-8")
        y = archive["Y"]
    if y.shape != (15, 15) or not np.isfinite(y).all() or np.linalg.matrix_rank(y) != 15:
        raise ValueError("The reduced complex admittance matrix must have full rank")
    fields = {n: [] for n in NERVES}
    potentials = {n: [] for n in NERVES}
    for port in labels:
        with np.load(path / (port + ".npz"), allow_pickle=False) as archive:
            for n in NERVES:
                if n+"_valid" in archive and not np.all(archive[n+"_valid"]):
                    raise ValueError(f"Invalid sampling mask for {port}, {n}")
                fields[n].append(archive[n+"_E"])
                potentials[n].append(archive[n+"_phi"])
    nerves = {}
    for n in NERVES:
        with np.load(path / f"path_{n}.npz", allow_pickle=False) as archive:
            p, s = archive["points_m"], archive["s_m"]
            if n not in override and "roi_m" not in archive:
                raise ValueError("Legacy path file requires a separate --roi JSON with arc bounds in metres")
            roi = np.asarray(override[n] if n in override else archive["roi_m"], dtype=float)
        e, phi = np.stack(fields[n]), np.stack(potentials[n])
        if s.ndim != 1 or len(s) < 3 or s[0] != 0 or np.any(np.diff(s) <= 0):
            raise ValueError(f"Invalid arc lengths for {n}")
        if p.shape != (len(s), 3) or e.shape != (15, len(s), 3) or phi.shape != (15, len(s)):
            raise ValueError(f"Misaligned coordinates, fields or potentials for {n}")
        if not all(np.isfinite(a).all() for a in (p, s, roi, e, phi)):
            raise ValueError(f"Nonfinite data for {n}")
        if roi.shape != (2,) or not s[0] <= roi[0] < roi[1] <= s[-1]:
            raise ValueError(f"Invalid ROI for {n}")
        if np.any(np.linalg.norm(np.diff(p, axis=0), axis=1) <= 0):
            raise ValueError(f"Duplicate path points for {n}")
        nerves[n] = Nerve(p, s, e, phi, roi)
    return Basis(y, nerves)


def prepare(manifest, destination):
    """All paths in the private JSON manifest resolve relative to that file."""
    from .native import IndependentSource
    path = Path(manifest)
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    ports = spec["ports"]
    if set(ports) != set(PORTS) or set(spec["nerves"]) != set(NERVES):
        raise ValueError("Expected all 15 labeled nonreference solves and three nerve paths")
    sources = [path.parent / ports[p] for p in PORTS]
    if len(set(p.resolve() for p in sources)) != 15:
        raise ValueError("Each port must point to a distinct unit-voltage solve")
    y = matrix(path.parent / spec["admittance"], "Y")
    if np.linalg.matrix_rank(y) != 15:
        raise ValueError("Singular reduced admittance matrix")
    np.savez(destination / "matrices.npz", Y=y, ports=np.asarray(PORTS))
    with closing(IndependentSource(sources[0])) as source:
        mesh = next(g for g in source.f["Meshes"].values() if "voxels" in g)
        rings = pad_geometry(mesh, source.axes)
    paths = {}
    for nerve, configuration in spec["nerves"].items():
        with np.load(path.parent / configuration["native_curve"], allow_pickle=False) as curve:
            key = "native_facet_points_m" if "native_facet_points_m" in curve else "points_m"
            facets = curve[key]
        line = loadmat(path.parent / configuration["line_mat"], variable_names=["Points", "Cells"])
        points = line["Points"]
        expected = np.c_[np.full(len(points)-1, 2), np.arange(len(points)-1), np.arange(1,len(points))]
        if not np.array_equal(line["Cells"].reshape(-1,3), expected):
            raise ValueError(f"MAT export must contain one ordered polyline for {nerve}")
        dense, arc, info = path_geometry(points, facets, rings)
        np.savez(
            destination / f"path_{nerve}.npz", points_m=dense, s_m=arc, roi_m=info["roi_m"],
            roi_method="projected_conductive_voxels_nominal_30mm_native_path",
            roi_axis_origin_m=rings["center1_m"], roi_axis_unit=rings["axis"],
            measured_ring_spacing_m=rings["pitch_m"], roi_extension_m=rings["roi_extension_m"],
            conductive_axial_bounds_m=rings["pad_axial_bounds_m"],
            roi_axial_bounds_m=rings["axial_bounds_m"],
        )
        paths[nerve] = dense
    for port, filename in zip(PORTS, sources):
        arrays = {}
        with closing(IndependentSource(filename)) as source:
            for name, points in paths.items():
                samples = [source.sample(points[i:i+32]) for i in range(0, len(points), 32)]
                arrays[name+"_E"] = np.concatenate([e for e, _ in samples])
                arrays[name+"_phi"] = np.concatenate([v for _, v in samples])
            if not source.edge_checks or not all(c["passed"] for c in source.edge_checks):
                raise ValueError(f"Native E versus potential-gradient check failed for {port}")
        np.savez_compressed(destination / (port+".npz"), **arrays)
    load_basis(destination)
