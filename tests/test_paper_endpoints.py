"""Analytical checks of the recording-site and timing rules."""
import unittest

import numpy as np

from mctis.mrg.endpoints import classify_sides
from mctis.mrg.first_propagation import midpoint_diagnostic
from mctis.mrg.protocol import DT, layout


def side(node, milliseconds, spatial=True):
    return dict(node=node, spatial_consistent=spatial,
                temporal=dict(full_record_times_s=[ms/1000 for ms in milliseconds]))


class DistalEndpoints(unittest.TestCase):
    def test_first_requires_two_stimulation_arrivals(self):
        for hz in (10, 25, 50):
            on, off, _ = layout(hz)
            milliseconds = DT * 1000
            left = side(40, [on*milliseconds])
            right = side(100, [(off-1)*milliseconds])
            self.assertIs(classify_sides([left, right], hz)["first"], True)
            right = side(100, [off*milliseconds])
            result = classify_sides([left, right], hz)
            self.assertIs(result["first"], False)
            self.assertEqual(result["sites"][1]["counts"], [0, 0, 0, 0, 0, 0, 1])

    def test_off_target_anywhere_in_the_post_offset_window(self):
        result = classify_sides([side(40, []), side(100, [250.])], 25)
        self.assertIs(result["first"], False)
        self.assertIs(result["arrival"], True)
        self.assertEqual(result["five"], "FAIL")
        self.assertIs(classify_sides([side(40, []), side(100, [])], 25)["arrival"], False)

    def test_uncertain_site_is_not_counted_as_propagation(self):
        for uncertain in (side(40, [9., 11.]), side(40, [11.], spatial=False)):
            result = classify_sides([uncertain, side(100, [12.])], 25)
            self.assertIsNone(result["first"])
            self.assertIs(result["arrival"], True)
            self.assertEqual(result["five"], "REVIEW")
            result = classify_sides([uncertain, side(100, [])], 25)
            self.assertIsNone(result["arrival"])

    def test_five_distinct_bursts_at_both_sites(self):
        times = [10+40*k+delta for k in range(5) for delta in (2., 4.)]
        result = classify_sides([side(40, times+[215.]), side(100, times)], 25)
        self.assertEqual(result["five"], "PASS")
        self.assertEqual(classify_sides([side(40, times), side(100, times[:-2])], 25)["five"], "FAIL")
        cross = [13., 15., 29., 31., 33., 49., 51., 53., 69., 71., 73., 89., 91., 93.]
        result = classify_sides([side(40, cross), side(100, cross)], 50)
        self.assertEqual(result["five"], "REVIEW")
        self.assertEqual(result["five_majority_reference"], "PASS")

    def test_unmappable_roi_does_not_gate_distal_endpoints(self):
        arc = np.arange(110) * .001
        for roi in ((.0500, .0501), (.001, .005), (-.001, .100)):
            _, diagnostic = midpoint_diagnostic(None, arc, roi, [40, 69], 4000, 84000)
            self.assertEqual(diagnostic["status"], "unavailable")
