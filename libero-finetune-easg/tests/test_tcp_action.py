import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert_libero_hdf5 import scale_pose_action
from evaluate import parsed_to_libero_action
from tcp_action import TcpAction


CONFIG = {"input_min": -1, "input_max": 1, "output_min": [-.05]*3 + [-.5]*3,
          "output_max": [.05]*3 + [.5]*3}


class TcpActionTest(unittest.TestCase):
    def test_observation_basis_and_rotation_sign(self):
        # At +90 degrees about hand Y: paper +X is base +Y, +Y is +Z, +Z is +X.
        obs = [0., np.pi/2, 0.]
        action = TcpAction.from_base(0, np.array([0., .02, 0., 0., 0., -.1]), obs, 1.)
        self.assertEqual(action.text(), "0|+1.00,+0.00,+0.00,+2.00|+0.00,+1.00,+0.00,-5.73|+1.00")
        cmd, _ = parsed_to_libero_action(TcpAction.parse(action.text()), CONFIG, obs)
        np.testing.assert_allclose(cmd, [0, .4, 0, 0, 0, -.2, -1], atol=.0001)

    def test_roundtrip_clipping_and_current_pose(self):
        rng = np.random.default_rng(42)
        for _ in range(150):
            cmd = rng.uniform(-1.2, 1.2, 7)
            obs = rng.normal(size=3)
            physical = scale_pose_action(cmd[:6], CONFIG)
            gripper = np.clip((1-cmd[6])/2, 0, 1)
            line = TcpAction.from_base(0, physical, obs, gripper).text()
            decoded, _ = parsed_to_libero_action(TcpAction.parse(line), CONFIG, obs)
            np.testing.assert_allclose(decoded, np.clip(cmd, -1, 1), atol=.016)

    def test_zero_after_rounding(self):
        physical = np.array([.00001, 0., 0., 0., -.00001, 0.])
        action = TcpAction.from_base(1, physical, [0., 0., 0.], 0.)
        self.assertEqual(action.text(), "1|+0.00,+0.00,+0.00,+0.00|+0.00,+0.00,+1.00,+0.00|+0.00")

    def test_renormalize_model_output(self):
        cmd = TcpAction.parse("0|+0.40,+0.00,+0.00,+2.00|+0.00,+0.00,+0.20,-8.00|+0.50")
        np.testing.assert_allclose(cmd.physical_base_pose([0., 0., 0.]),
                                   [0., .02, 0., 0., 0., np.deg2rad(-8.)])

    def test_reject_invalid_predictions(self):
        for line in ["0|+0.00,+0.00,+0.00,+1.00|+0.00,+0.00,+1.00,+0.00|+1.00",
                     "1|+1.00,+0.00,+0.00,-1.00|+0.00,+0.00,+1.00,+0.00|+1.00",
                     "1|+1.00,+0.00,+0.00,+1.00|+0.00,+0.00,+1.00,+0.00|+2.00",
                     "0|0:0.00|0:0.00|0:0.00|0:0.00|0:0.00|0:0.00"]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                TcpAction.parse(line)
