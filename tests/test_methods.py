"""Small numerical checks using analytical inputs generated in memory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mctis.basis.library import Basis, Nerve
from mctis.cli import main
from mctis.mrg.five_beat_response import classify_site
from mctis.mrg.protocol import DT, carrier_waves, layout
from mctis.mrg.solver import compartment_drive_mV
from mctis.mrg.study import boundary
from mctis.optimization.scoring import decode, Scorer


class MethodChecks(unittest.TestCase):
    def test_positive_budget_and_return_current(self):
        currents = decode(np.linspace(0, 1, 17))
        np.testing.assert_allclose(currents.sum(axis=1), 0, atol=1e-15)
        np.testing.assert_allclose(currents.clip(min=0).sum(), .002)
        self.assertNotEqual(currents[0, 0], 0)
        self.assertTrue(np.all(currents[0]*currents[1] == 0))

    def test_complex_reconstruction_and_axial_gradient(self):
        arc = np.linspace(0., .02, 81)
        points = np.c_[arc, np.zeros((len(arc), 2))]
        field = np.zeros((15, len(arc), 3), complex)
        field[0, :, 0] = (1+2j)*arc
        potential = -.5*field[:, :, 0]*arc
        nerves = {n:Nerve(points, arc, scale*field, scale*potential, [.003, .017])
                  for n, scale in (("median", 1.), ("ulnar", .25), ("radial", .5))}
        basis = Basis(np.eye(15, dtype=complex)*(1+2j), nerves)
        currents = np.zeros((2, 16))
        currents[:, 1] = [1., .75]
        currents[:, 0] = -currents[:, 1]
        e, v = basis.reconstruct(currents)["median"]
        np.testing.assert_allclose(e[0, :, 0], arc, atol=1e-14)
        np.testing.assert_allclose(v[1], -.375*arc**2, atol=1e-14)
        np.testing.assert_allclose(Scorer(basis, "median").evaluate(currents),
                                   [-1.5, .875/1.5, .75], atol=1e-12)

    def test_five_period_gate_and_complex_phase(self):
        for beat in (10, 25, 50):
            on, off, steps = layout(beat)
            w = carrier_waves(beat)
            self.assertEqual(w.shape, (4, steps))
            self.assertEqual(off-on, 5*round(1/(beat*DT)))
            self.assertFalse(w[:, :on].any())
            self.assertFalse(w[:, off:].any())
            np.testing.assert_allclose(w[:, on], [0, 0, 1, 1])
            times = [10+k*1000/beat+d for k in range(5) for d in (1., 3.)]
            self.assertEqual(classify_site(times, beat)["state"], "PASS")
            self.assertEqual(classify_site(times[:-2], beat)["state"], "FAIL")

    def test_full_path_complex_reference_before_compartment_interpolation(self):
        arc = np.arange(5.)
        sections = np.array([.5, 1., 2.5])
        phi = np.array([[0, 1, 2, 3, 9], [4, 2, 0, -2, -4]], dtype=float)
        phi = np.array([phi[0]*(1+2j), phi[1]*(2-3j)])
        original = phi.copy()
        # The means over the complete paths are 3+6j and 0. Compartments
        # cover only a subset of the path, so subtracting later would differ.
        expected = np.array([[-2.5, -2., -.5], [6., 4., -2.],
                             [-5., -4., -1.], [-9., -6., 3.]])
        for offset in (np.zeros((2, 1)), np.array([[8-7j], [-3+5j]])):
            drive = compartment_drive_mV(phi + offset, arc, sections, alpha=2)
            np.testing.assert_allclose(drive, 2000*expected)
        compartment_drive_mV(phi, arc, sections, alpha=1)
        np.testing.assert_array_equal(phi, original)

    def test_nonmonotonic_and_unresolved_observations(self):
        signs = {0.:{"B":False}, 1.:{"B":None}, 2.:{"B":True}, 3.:{"B":False}}
        bounds = boundary(signs, "B", .01)
        self.assertEqual(bounds["status"], "review_in_bracket")
        self.assertEqual(bounds["later_failures"], [3.])

    def test_threshold_command_default_and_override(self):
        limits = {"A": .371, "B": .593, "N": .887}
        with TemporaryDirectory() as tmp, patch("mctis.cli.load_basis"), patch("mctis.mrg.study.Study") as study:
            study.return_value.evaluate.side_effect = lambda a, dest: {k: a >= limit for k, limit in limits.items()}
            for tolerance, args in ((.001, []), (.01, ["--tolerance", ".01"])):
                dest = Path(tmp) / str(tolerance)
                argv = ["mctis", "thresholds", "basis", "prescription", str(dest), "--grid", "0", "1", *args]
                with patch("sys.argv", argv):
                    main()
                report = json.loads((dest / "thresholds.json").read_text(encoding="utf8"))
                self.assertEqual(report["relative_tolerance"], tolerance)
                for key, limit in limits.items():
                    row = report[key]
                    self.assertEqual(row["status"], "bracketed")
                    low, high = row["lower_fail"], row["lowest_pass"]
                    self.assertLess(low, limit)
                    self.assertGreaterEqual(high, limit)
                    self.assertLessEqual((high - low) / high, tolerance)
