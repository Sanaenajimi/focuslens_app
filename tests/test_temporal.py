import unittest
from src.config import FocusLensConfig
from src.temporal import TemporalAnalyzer


class TemporalTests(unittest.TestCase):
    def test_missing_face_is_unknown_not_closed(self):
        analyzer = TemporalAnalyzer(FocusLensConfig(), .208)
        for i in range(60):
            result = analyzer.update(i / 10, False, None, None, None, None)
        self.assertEqual(result["perclos"], 0)
        self.assertEqual(result["perclos_coverage"], 0)
        self.assertEqual(result["eye_state"], "unknown")

    def test_switch_does_not_create_velocity(self):
        analyzer = TemporalAnalyzer(FocusLensConfig(), .208)
        for i in range(60):
            analyzer.update(i / 10, True, .3, None, 0, 0, None, "ear")
        analyzer.update(6, True, .3, None, 0, 0, .95, "cnn")
        analyzer.update(6.1, True, .3, None, 0, 0, None, "ear")
        self.assertFalse(analyzer._vel_buf)

    def test_gap_does_not_fabricate_prolonged_closure(self):
        analyzer = TemporalAnalyzer(FocusLensConfig(calib_seconds=0, cnn_ema_alpha=1), .208)
        analyzer.update(.1, True, .3, None, 0, 0, 1, "cnn")
        for i in range(2, 6):
            result = analyzer.update(i / 10, True, .3, None, 0, 0, 0, "cnn")
        self.assertEqual(result["eye_state"], "closed")
        result = analyzer.update(.6, False, None, None, None, None)
        self.assertEqual(result["eye_state"], "unknown")
        self.assertEqual(result["closed_duration"], 0)
        result = analyzer.update(5, True, .3, None, 0, 0, 1, "cnn")
        self.assertEqual(result["eye_state"], "open")
        self.assertFalse(result["microsleep"])


if __name__ == "__main__":
    unittest.main()
