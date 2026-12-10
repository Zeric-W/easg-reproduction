"""Project the positive TCP axes onto the original LIBERO wrist-camera RGB."""
import xml.etree.ElementTree as ET

import numpy as np
from PIL import ImageDraw

from tcp_action import TCP_IN_HAND


COMPASS_VIEW = "tcp-compass-three"
COMPASS_TWO = "tcp-compass-two"
WRIST_VIEWS = ("raw", "tcp-axes", COMPASS_TWO, COMPASS_VIEW)
COMPASS_ORDER = ("external", "wrist_tcp_axes", "raw_wrist")
AXIS_LENGTH_M = 0.025
AXES_HINT = (" The wrist image marks the TCP origin with a white dot. "
             "Red X, green Y and blue Z show the positive TCP axes. Each segment is 2.5 cm long.")


def compass_order(mode):
    return {COMPASS_TWO: COMPASS_ORDER[:2], COMPASS_VIEW: COMPASS_ORDER}[mode]


def view_prompt(prompt, mode):
    if mode in (COMPASS_TWO, COMPASS_VIEW):
        original = "Control the LIBERO Panda using the external camera (image 1) and the wrist camera (image 2)."
        heading = ("Image 1 is the external RGB view. Image 2 is the wrist RGB with the TCP "
                   "compass. Image 3 is the same wrist RGB without markings. A white point is "
                   "the TCP origin. Red X, green Y and blue Z are the positive TCP axes, "
                   "each 2.5 cm long.")
        if mode == COMPASS_TWO:
            heading = heading.replace(" Image 3 is the same wrist RGB without markings.", "")
        return heading + "\n" + prompt.removeprefix(original + "\n")
    return prompt + AXES_HINT if mode == "tcp-axes" else prompt


def isaac_projection(info, size):
    """Project the same four metric points using the Isaac ROS optical frame (+Z forward)."""
    origin = np.asarray(info["tcp_in_wrist_camera_m"])
    basis = np.asarray(info["tcp_axes_in_wrist_camera"])
    points = np.vstack((origin, origin + AXIS_LENGTH_M * basis.T))
    if np.any(points[:, 2] <= 0):
        raise ValueError("TCP axes cross the Isaac camera near plane")
    pixels = points @ np.asarray(info["wrist_K"]).T
    uv = pixels[:, :2] / pixels[:, 2:3]
    # PIL resize maps pixel centres, including for the non-square Isaac camera.
    return (uv + 0.5) * (np.asarray(size) / info["wrist_resolution"]) - 0.5


def project_axes(origin, basis, camera_position, camera_rotation, fovy_deg, width, height, inverted=False):
    # Rows are points in MuJoCo camera coordinates: +X right, +Y up, -Z forward.
    points = np.vstack((origin, origin + AXIS_LENGTH_M * basis.T))
    points = (points - camera_position) @ camera_rotation
    depth = -points[:, 2]
    if np.any(depth <= 0):
        raise ValueError("TCP axes cross the wrist-camera near plane")
    focal_px = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.)
    uv = points[:, :2] / depth[:, None] * focal_px
    uv[:, 0] += (width - 1) / 2.
    uv[:, 1] = (height - 1) / 2. - uv[:, 1]
    if inverted:
        uv[:, 1] = height - 1 - uv[:, 1]
    return uv.tolist()


def local_pose(node):
    # LIBERO stores compiled MJCF with wxyz quaternions.
    pos = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
    quat = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    w, x, y, z = quat / np.linalg.norm(quat)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    pose = np.eye(4)
    pose[:3, :3] += 2. * (w * skew + skew @ skew)
    pose[:3, 3] = pos
    return pose


def demo_projection(model_xml, width, height, inverted):
    hand = ET.fromstring(model_xml).find(".//body[@name='robot0_right_hand']")
    if hand is None:
        raise ValueError("Expected a LIBERO Panda hand in the demonstration model")
    parents = {child: parent for parent in hand.iter() for child in parent}

    def in_hand(node):
        if node is None:
            raise ValueError("Missing Panda wrist camera or grip site in model_file")
        transform = np.eye(4)
        while node is not hand:
            transform = local_pose(node) @ transform
            node = parents[node]
        return transform

    camera = hand.find(".//camera[@name='robot0_eye_in_hand']")
    cam_pose = in_hand(camera)
    tcp = in_hand(hand.find(".//site[@name='gripper0_grip_site']"))
    return project_axes(tcp[:3, 3], TCP_IN_HAND, cam_pose[:3, 3], cam_pose[:3, :3],
                        float(camera.get("fovy", "45")), width, height, inverted)


def live_projection(env, basis, width, height):
    sim = env.sim
    camera = sim.model.camera_name2id("robot0_eye_in_hand")
    origin = sim.data.site_xpos[env.robots[0].eef_site_id]
    return project_axes(origin, basis, sim.data.cam_xpos[camera],
                        sim.data.cam_xmat[camera].reshape(3, 3), sim.model.cam_fovy[camera],
                        width, height)


def draw_axes(image, coordinates):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    origin, *tips = [tuple(np.rint(point).astype(int)) for point in coordinates]
    for tip, axis, color in zip(tips, "XYZ", ("#ff4040", "#39e664", "#479aff")):
        draw.line((origin, tip), fill=color, width=2)
        left, top, right, bottom = draw.textbbox((0, 0), axis, stroke_width=1)
        x = min(max(tip[0] + 2, -left), image.width - right - 1)
        y = min(max(tip[1] - bottom // 2, -top), image.height - bottom - 1)
        draw.text((x, y), axis, fill=color, stroke_width=1, stroke_fill="black")
    x, y = origin
    draw.ellipse((x-2, y-2, x+2, y+2), fill="white", outline="black")
    return image
