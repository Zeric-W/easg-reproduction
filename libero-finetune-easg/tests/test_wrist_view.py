import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wrist_view import demo_projection, draw_axes


class WristViewTest(unittest.TestCase):
    def test_hand_camera_extrinsics_and_export_orientation(self):
        # Camera looks along hand +Z with image right along +X.
        xml = """<mujoco><worldbody><body name="robot0_right_hand">
          <camera name="robot0_eye_in_hand" pos="0.02 0 0" quat="0 1 0 0" fovy="90"/>
          <body pos="0 0 0.10"><site name="gripper0_grip_site"/></body>
        </body></worldbody></mujoco>"""
        uv = np.asarray(demo_projection(xml, 200, 100, inverted=False))
        # Origin, hand +Y, hand -X, hand +Z in order.
        np.testing.assert_allclose(uv, [[89.5, 49.5], [89.5, 62], [77, 49.5], [91.5, 49.5]])
        inverted = np.asarray(demo_projection(xml, 200, 100, inverted=True))
        np.testing.assert_allclose(uv[:, 0], inverted[:, 0])
        np.testing.assert_allclose(99-uv[:, 1], inverted[:, 1])
        raw = Image.new("RGB", (200, 100))
        annotated = draw_axes(raw, uv)
        self.assertEqual(raw.getbbox(), None)
        self.assertIsNotNone(annotated.getbbox())
