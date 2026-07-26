from __future__ import annotations

import contextlib
import io
import unittest

from scripts import check_chapter5_wlc_multihigh_cauchy_no_go as checker


class CheckChapter5WLCMultiHighCauchyNoGoTests(unittest.TestCase):
    def test_smoke_checker_reports_the_fail_closed_sector_pattern(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = checker.main(["--mode", "smoke"])

        output = stream.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("k2_route_excluded=true", output)
        self.assertIn("k3_route_excluded=true", output)
        self.assertIn("k4_route_excluded=false", output)
        self.assertIn("multihigh_sector_certified=false", output)
        self.assertIn("continuum_source_enclosed=false", output)
        self.assertIn("check=passed", output)


if __name__ == "__main__":
    unittest.main()
