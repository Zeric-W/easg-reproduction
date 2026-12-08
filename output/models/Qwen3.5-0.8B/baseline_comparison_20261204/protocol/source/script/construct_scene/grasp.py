"""Grasp and hold an object in the standard EASG tabletop layout."""

from construct_scene.pick_place import PickPlaceScene


class GraspScene(PickPlaceScene):
    lift_threshold_m = 0.06
    contact_threshold_n = 0.1
    hold_threshold_s = 0.5

    def initialize_task(self):
        super().initialize_task()
        self.hold_start = None
        self.current_hold_s = 0.0
        self.longest_hold_s = 0.0

    def task_sample(self):
        sample = super().task_sample()
        lift = sample["block"][2] - self.initial_object[2]
        held = lift > self.lift_threshold_m and min(sample["finger_contact_N"]) > self.contact_threshold_n
        if held:
            if self.hold_start is None:
                self.hold_start = sample["time"]
            self.current_hold_s = sample["time"] - self.hold_start
        else:
            self.hold_start = None
            self.current_hold_s = 0.0
        self.longest_hold_s = max(self.longest_hold_s, self.current_hold_s)
        sample["grasp_hold_s"] = self.current_hold_s
        return sample

    def evaluate(self):
        position = self.grasp_object.pose()[0]
        lift = float(position[2] - self.initial_object[2])
        forces = self.contacts(0)
        return {
            "task": "grasp",
            "success": bool(self.current_hold_s >= self.hold_threshold_s
                            and lift > self.lift_threshold_m
                            and min(forces) > self.contact_threshold_n),
            "target_object": self.grasp_object.label,
            "initial_block_position": self.initial_object.tolist(),
            "final_block_position": position.tolist(),
            "max_lift_m": self.max_lift,
            "final_lift_m": lift,
            "finger_contact_N": forces,
            "current_hold_s": self.current_hold_s,
            "longest_hold_s": self.longest_hold_s,
            "lift_threshold_m": self.lift_threshold_m,
            "hold_threshold_s": self.hold_threshold_s,
            "contact_threshold_N": self.contact_threshold_n,
            "physics_only": True,
            "object_poses_sent_to_vlm": False,
        }
