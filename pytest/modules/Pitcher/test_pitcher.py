"""Tests for pitcher.py"""

import os
import unittest
import src.modules.Pitcher.pitcher as test_subject
import pytest
from src.modules.plot import plot


class PitcherTest(unittest.TestCase):
    @pytest.mark.skip(reason="Skipping this FUNCTION level test, can be used for manual tests")
    def test_get_pitch_with_crepe_file(self):
        # Arrange
        test_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.abspath(test_dir + "/../../..")
        # test_file_abs_path = os.path.abspath(root_dir + "/test_input/audio_denoised.wav")
        test_file_abs_path = os.path.abspath(root_dir + "/test_input/test_denoised.wav")
        test_output = root_dir + "/test_output"

        # Act
        pitched_data = test_subject.get_pitch_with_file(test_file_abs_path)
        # test_subject.get_pitch_with_crepe_file(test_file_abs_path, 'full', 'cpu', batch_size=1024)
        plot(pitched_data, test_output, title="pitching test")
        print("done")

    def test_get_loudness(self):
        # One second of a full scale sine wave, then one second at a tenth of it, then silence
        import numpy as np
        sample_rate = 16000
        tone = np.sin(2 * np.pi * 440 * np.arange(sample_rate) / sample_rate).astype(np.float32)
        audio = np.concatenate([tone, 0.1 * tone, np.zeros(sample_rate, dtype=np.float32)])

        loudness = test_subject.get_loudness(audio, sample_rate, [0.5, 1.5, 2.5])

        self.assertAlmostEqual(loudness[0], -3.0, delta=0.1)
        self.assertAlmostEqual(loudness[1], -23.0, delta=0.1)
        self.assertLess(loudness[2], -90)

if __name__ == "__main__":
    unittest.main()
