from __future__ import annotations

import contextlib
import io
import unittest

from scripts import check_chapter5_wlc_full_cauchy_no_go as checker


class CheckChapter5WLCFullCauchyNoGoTests(unittest.TestCase):
    def test_smoke_checker_excludes_only_the_proof_route(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = checker.main(["--mode", "smoke"])

        output = stream.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("proof_route_excluded=true", output)
        self.assertIn("multiplier_derivative_charges_used=false", output)
        self.assertIn("high_sector_certified=false", output)
        self.assertIn("continuum_source_enclosed=false", output)
        self.assertIn("continuum_coercivity=false", output)
        self.assertIn("check=passed", output)


if __name__ == "__main__":
    unittest.main()
