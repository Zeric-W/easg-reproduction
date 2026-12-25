"""Check the converter and controller agree on physical actions and gripper signs."""
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert_libero_hdf5 import converted_arm_action, format_answer
from evaluate import parse_action_text, parsed_to_libero_action, wrist_optical_to_world
from validate_dataset import validate_answer

class RoundtripTest(unittest.TestCase):
    def test_signed_pose_and_both_gripper_states(self):
        config = {"input_min": -1, "input_max": 1,
                  "output_min": [-.05]*3 + [-.5]*3,
                  "output_max": [.05]*3 + [.5]*3}
        for gripper in (-1, 1):
            with self.subTest(gripper=gripper):
                raw = np.array([.25, -.4, .1, -.2, .3, .4, gripper])
                text = format_answer(0, converted_arm_action(raw, config))
                self.assertEqual(len(text.split("|")), 7)
                validate_answer(text, "roundtrip")
                restored, _ = parsed_to_libero_action(parse_action_text(text), config)
                np.testing.assert_allclose(restored, raw, atol=0.001)

    def test_wrist_pose_uses_camera_axes_before_controller_scale_and_clip(self):
        # MuJoCo camera +X points along world +Y and its +Z points along world +Z.
        gl = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        sim = SimpleNamespace(model=SimpleNamespace(camera_name2id={"robot0_eye_in_hand": 0}.__getitem__),
                              data=SimpleNamespace(cam_xmat=gl.reshape(1, 9)))
        basis = wrist_optical_to_world(sim)
        np.testing.assert_array_equal(basis, [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
        parsed = parse_action_text(format_answer(0, dict(translation_cm=[3, 2, 4],
            rotation_axis_angle_deg=[-3, 2, 1], gripper_state=1.0)))
        limits = [.01, .05, .08, .05, .1, .2]
        config = {"output_min": (-np.array(limits)).tolist(), "output_max": limits}
        action, record = parsed_to_libero_action(parsed, config, optical_to_world=basis)
        physical = np.r_[[.02, .03, -.04], np.deg2rad([2, -3, -1])]
        np.testing.assert_allclose(record["physical_pose_m_rad"], physical)
        np.testing.assert_allclose(action[:6], np.clip(physical / limits, -1, 1))
        self.assertTrue(record["pose_was_clipped"])
        self.assertEqual(action[6], -1.)
