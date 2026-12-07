"""ROI checks using synthetic voxel labels, nerve trajectories and port arrays."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from mctis.basis.geometry import arc, pad_geometry, path_geometry
from mctis.basis.library import NERVES, PORTS, load_basis


class RegionChecks(unittest.TestCase):
    def test_project_occupied_cells_and_extend_by_nominal_spacing(self):
        axis = np.arange(111)*0.001
        axes = (axis, axis, axis)
        mesh = {name: np.zeros((110, 110, 110), dtype=np.uint8)
                for name in ("voxels", "edges0", "edges1", "edges2")}
        mesh["index_map"] = np.arange(33)
        names = {}
        mesh["name_map"] = SimpleNamespace(attrs=names)
        corners = []
        for label, (ring, position) in enumerate(product((1, 2), range(1, 9)), 1):
            # The second ring is shifted in all three axes. Pads occupy a diagonal
            # subset of their bounding boxes. All coordinates below are synthetic.
            angle = (position-1)*np.pi/4
            base = np.array([42, 50+int(20*np.cos(angle)), 50+int(20*np.sin(angle))])
            center = base + (ring-1)*np.array([20, 8, -5])
            names[f"v{label}"] = f"Sponge {ring}-{position}".encode()
            names[f"v{label+16}"] = f"Electrode {ring}-{position}".encode()
            mesh["edges0"][tuple(center)] = label+16
            for shift in ([0, 0, 0], [1, -2, 1], [-1, 2, -1]):
                cell = center + shift
                mesh["voxels"][tuple(cell)] = label
                corners.extend(axis[cell+offset] for offset in product((0, 1), repeat=3))
        geometry = pad_geometry(mesh, axes)
        projected = (np.array(corners)-geometry["center1_m"]) @ geometry["axis"]
        bounds = np.array([projected.min(), projected.max()])
        np.testing.assert_allclose(geometry["pad_axial_bounds_m"], bounds)
        np.testing.assert_allclose(geometry["axial_bounds_m"], bounds+[-.030, .030])
        self.assertGreater(abs(geometry["pitch_m"]-.030), .003)

    def test_native_intersections_in_either_path_direction(self):
        ring = dict(center1_m=[0, 0, 0], axis=[1, 0, 0], axial_bounds_m=[.010, .035])
        native = np.array([[0, 0, 0], [.010, .002, 0], [.025, .005, 0], [.045, 0, 0]])
        s = arc(native)
        expected = np.array([s[1], (s[2]+s[3])/2])
        # The sparse export omits native vertices. One plane lands exactly on a
        # native vertex and the other between vertices.
        for old, bounds in ((native[[0, -1]], expected), (native[[-1, 0]], s[-1]-expected[::-1])):
            _, dense_s, info = path_geometry(old, native, ring)
            np.testing.assert_allclose(info["roi_m"], bounds)
            self.assertLessEqual(np.diff(dense_s).max(), .00025+1e-12)

    def test_legacy_path_roi_and_explicit_override(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            s = np.array([0., .05, .1])
            p = np.c_[s, np.zeros((len(s), 2))]
            np.savez(folder/"matrices.npz", Y=np.eye(15), ports=PORTS)
            arrays = {n+"_E": np.zeros_like(p) for n in NERVES}
            arrays.update({n+"_phi": np.zeros_like(s) for n in NERVES})
            for port in PORTS:
                np.savez(folder/(port+".npz"), **arrays)
            for n in NERVES:
                np.savez(folder/f"path_{n}.npz", points_m=p, s_m=s, roi_m=[.01, .08])
            np.testing.assert_allclose(load_basis(folder).nerves["median"].roi, [.01, .08])
            override = folder/"intervals.json"
            override.write_text(json.dumps({n: [.02, .07] for n in NERVES}), encoding="utf8")
            np.testing.assert_allclose(load_basis(folder, override).nerves["median"].roi, [.02, .07])
            np.savez(folder/"path_median.npz", points_m=p, s_m=s)
            with self.assertRaisesRegex(ValueError, "separate --roi"):
                load_basis(folder)
            np.testing.assert_allclose(load_basis(folder, override).nerves["median"].roi, [.02, .07])
