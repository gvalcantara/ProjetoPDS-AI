"""Tests for BAS event decoding and the public event representation."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("bas_test_module", Path(__file__).resolve().parents[1] / "src/ball_actions.py")
bas = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bas
spec.loader.exec_module(bas)


class TestDecodificador(unittest.TestCase):
    def test_local_peaks_nms_and_simultaneous_classes(self):
        p = np.zeros((5, 13), dtype=np.float32)
        p[:, 0] = 0.1
        p[:, 1] = [0.2, 0.9, 0.8, 0.7, 0.1]
        p[:, 8] = [0.0, 0.8, 0.1, 0.6, 0.0]
        decoder = bas.DecodificadorAcoesBAS({"nms_window_s": 2.0, "min_confidence": 0.3})
        events = decoder.decodificar(p, [0, 1, 2, 3, 4])
        self.assertEqual([(e.rotulo, e.instante) for e in events], [("Pass", 1.0), ("Shot", 1.0)])
        self.assertAlmostEqual(events[0].confianca, 0.9, places=6)

    def test_background_and_invalid_time(self):
        p = np.zeros((2, 13), dtype=np.float32)
        p[:, 0] = 0.8
        p[0, 1] = 0.7
        decoder = bas.DecodificadorAcoesBAS({})
        self.assertEqual(decoder.decodificar(p, [0, 1]), [])
        with self.assertRaises(ValueError):
            decoder.decodificar(p, [1, 1])

    def test_empty_input(self):
        self.assertEqual(bas.DecodificadorAcoesBAS({}).decodificar(np.empty((0, 13)), []), [])


if __name__ == "__main__":
    unittest.main()
