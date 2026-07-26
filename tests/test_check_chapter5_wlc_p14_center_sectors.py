from __future__ import annotations

import contextlib
import io
import unittest

from scripts import check_chapter5_wlc_p14_center_sectors as checker


class CheckChapter5WLCP14CenterSectorsTests(unittest.TestCase):
    def test_gate_rejects_a_row_from_the_wrong_repeated_degree(self):
        self.assertEqual(
            checker.failed_gate(
                checker._smoke_row(),
                expected_degree=16,
            ),
            "production_certificate",
        )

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
        self.assertIn("check=passed", output)


if __name__ == "__main__":
    unittest.main()
