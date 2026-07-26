from __future__ import annotations

import contextlib
import io
import unittest

from scripts import check_chapter5_wlc_p16_center_sectors as checker


class CheckChapter5WLCP16CenterSectorsTests(unittest.TestCase):
    def test_smoke_checker_closes_only_the_repeated_center_sectors(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = checker.main(["--mode", "smoke"])

        output = stream.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("center_repeated_degree_sectors_certified=true", output)
        self.assertIn("uniform_all_degree_comparison=false", output)
        self.assertIn("distinct_high_degrees_enclosed=false", output)
        self.assertIn("full_p2468_ball_enclosed=false", output)
        self.assertIn("continuum_source_enclosed=false", output)
        self.assertIn("continuum_coercivity=false", output)
        self.assertIn("check=passed", output)


if __name__ == "__main__":
    unittest.main()
