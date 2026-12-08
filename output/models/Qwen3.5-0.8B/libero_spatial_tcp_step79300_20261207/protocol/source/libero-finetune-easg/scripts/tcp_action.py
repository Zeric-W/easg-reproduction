"""Single-step EASG text actions for the LIBERO Panda, in centimeters and degrees."""

from dataclasses import dataclass
import re

import numpy as np


SCHEMA = "libero_panda_tcp_direction_magnitude_v1"
# robot0_eef_quat is the orientation of robot0_right_hand. In that body frame
# the positive finger joint opens along +Y and the approach axis is +Z.
TCP_IN_HAND = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
DECIMAL = r"[+-][0-9]+\.[0-9]{2}"
FOUR = ",".join([DECIMAL] * 4)
ACTION_PATTERN = rf"[01]\|{FOUR}\|{FOUR}\|{DECIMAL}"


def tcp_to_base(hand_rotvec_rad):
    """Rotation from the current paper TCP axes to the OSC base axes."""
    w = np.asarray(hand_rotvec_rad, dtype=np.float64)
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError("Expected a finite observed ee_ori rotation vector")
    angle = np.linalg.norm(w)
    if angle == 0:
        return TCP_IN_HAND.copy()
    x, y, z = w / angle
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rotation = np.eye(3) + np.sin(angle) * skew + (2 * np.sin(angle / 2)**2) * (skew @ skew)
    return rotation @ TCP_IN_HAND


def direction_magnitude(vector, *, rotation=False):
    magnitude = float(np.linalg.norm(vector))
    if not np.isfinite(magnitude):
        raise ValueError("Non-finite motion")
    if round(magnitude, 2) == 0:
        return ([0., 0., 1.] if rotation else [0., 0., 0.]), 0.
    direction = vector / magnitude
    # (axis, angle) and (-axis, -angle) describe the same rotation.
    # Make the largest absolute axis component positive, ties in XYZ order.
    if rotation and direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
        magnitude = -magnitude
    return direction.tolist(), magnitude


def fixed(value):
    value = round(float(value), 2)
    return f"{value if value else 0.:+.2f}"


@dataclass
class TcpAction:
    task_state: int
    direction: list[float]
    distance_cm: float
    axis: list[float]
    angle_deg: float
    gripper: float

    @classmethod
    def from_base(cls, state, physical_m_rad, hand_rotvec_rad, gripper):
        basis = tcp_to_base(hand_rotvec_rad)
        direction, distance = direction_magnitude(basis.T @ physical_m_rad[:3] * 100)
        axis, angle = direction_magnitude(basis.T @ np.degrees(physical_m_rad[3:]), rotation=True)
        return cls(state, direction, distance, axis, angle, gripper)

    def text(self):
        translation = ",".join(map(fixed, [*self.direction, self.distance_cm]))
        rotation = ",".join(map(fixed, [*self.axis, self.angle_deg]))
        return "|".join([str(self.task_state), translation, rotation, fixed(self.gripper)])

    @classmethod
    def parse(cls, text):
        if not re.fullmatch(ACTION_PATTERN, text):
            raise ValueError(f"Expected a four-field signed EASG action, got {text!r}")
        state, translation, rotation, gripper = text.split("|")
        *direction, distance = map(float, translation.split(","))
        *axis, angle = map(float, rotation.split(","))
        action = cls(int(state), direction, distance, axis, angle, float(gripper))
        if not np.isfinite([*direction, distance, *axis, angle, action.gripper]).all():
            raise ValueError("Non-finite action")
        if distance < 0 or not 0 <= action.gripper <= 1:
            raise ValueError("Expected nonnegative distance and gripper openness in [0,1]")
        for vector, magnitude in ((direction, distance), (axis, angle)):
            if magnitude and not any(vector):
                raise ValueError("A nonzero motion needs a nonzero direction or axis")
        return action

    def physical_base_pose(self, hand_rotvec_rad):
        basis = tcp_to_base(hand_rotvec_rad)

        def base_delta(vector, magnitude):
            if magnitude == 0:
                return np.zeros(3)
            return (basis @ vector) * (magnitude / np.linalg.norm(vector))

        return np.concatenate([base_delta(self.direction, self.distance_cm / 100.),
                               base_delta(self.axis, np.deg2rad(self.angle_deg))])
