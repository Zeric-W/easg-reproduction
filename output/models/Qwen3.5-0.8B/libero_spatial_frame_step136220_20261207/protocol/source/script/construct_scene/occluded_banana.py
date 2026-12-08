"""Banana pick/place with a movable book and an optional state-triggered task switch."""

import json

import numpy as np

from construct_scene.geometry import world_bounds
from construct_scene.pick_place import PickPlaceScene


BANANA_LIFT_M = 0.06
BOOK_LIFT_M = 0.03
CONTACT_N = 0.1
IN_PLACE_RADIUS_M = 0.05
SUPPORTED_TOLERANCE_M = 0.012
REST_SPEED_M_S = 0.02
SWITCH_INSTRUCTION = (
    "The task has changed. Follow this current task in place of the earlier white plate task. "
    "Set the banana down gently on the workmat directly below its current position and release it there. "
    "Then grasp the book and lift it at least 3 cm clear of the workmat. Keep holding the book."
)
BOOK_SIDE_GRASP_HINT = (
    " The gripper opening is too narrow to span the book from above. "
    "You can try approaching from the side and pinching an exposed edge across the book's thickness."
)


class OccludedBananaScene(PickPlaceScene):
    def __init__(self, app, assets, *, switch_to_book, book_side_grasp_hint=False, **options):
        self.switch_to_book = switch_to_book
        self.switch_instruction = (
            SWITCH_INSTRUCTION + BOOK_SIDE_GRASP_HINT
            if book_side_grasp_hint else SWITCH_INSTRUCTION
        )
        super().__init__(app, assets, **options)

    def build_task(self):
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import Gf, UsdGeom

        super().build_task()
        path = "/World/Book"
        book = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
        translate, scale = book.GetOrderedXformOps()
        orient = book.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        # Raise the edge overlapping the banana while the opposite edge rests on the mat.
        orient.Set(Gf.Rotation(Gf.Vec3d(0, 1, 0), -7.0).GetQuat())
        book.SetXformOpOrder([translate, orient, scale])
        bounds = world_bounds(self.stage, path)
        offset = np.array([
            -0.184 - bounds[:, 0].mean(),
            -0.140 - bounds[:, 1].mean(),
            self.config.workmat_top_m + 0.001 - bounds[0, 2],
        ])
        translate.Set(Gf.Vec3d(*(np.array(translate.Get()) + offset)))
        self.book = self.world.scene.add(SingleRigidPrim(path, name="occluding_book"))
        self.contact_targets.append(path)

    def initialize_task(self):
        super().initialize_task()
        self.start_tick = self.tick
        self.initial_book = self.book.get_world_pose()[0].copy()
        self.max_book_lift = 0.0
        self.first_banana_lift = None
        self.task_switch = None
        self.banana_release = None

    def after_prepare(self):
        super().after_prepare()
        banana_bounds = world_bounds(self.stage, self.grasp_object.prim_path)
        book_bounds = world_bounds(self.stage, self.book.prim_path)
        overlap = np.maximum(
            0, np.minimum(banana_bounds[1, :2], book_bounds[1, :2])
            - np.maximum(banana_bounds[0, :2], book_bounds[0, :2]),
        )
        (self.output / "occlusion_layout.json").write_text(json.dumps({
            "book": self.objects["Book"]["asset"],
            "banana_bounds_world_m": banana_bounds.tolist(),
            "book_bounds_world_m": book_bounds.tolist(),
            "book_settled_position_m": self.initial_book.tolist(),
            "overlap_fraction_of_banana_xy_bounds": float(
                np.prod(overlap) / np.prod(banana_bounds[1, :2] - banana_bounds[0, :2])
            ),
        }, indent=2) + "\n")

    def event(self):
        return {
            "physics_tick": self.tick,
            "simulation_seconds": (self.tick - self.start_tick) * self.world.get_physics_dt(),
        }

    def task_sample(self):
        sample = super().task_sample()
        banana_lift = sample["block"][2] - self.initial_object[2]
        if self.first_banana_lift is None and banana_lift > BANANA_LIFT_M and min(sample["finger_contact_N"]) > CONTACT_N:
            self.first_banana_lift = {
                **self.event(),
                "lift_m": banana_lift,
                "finger_contact_N": sample["finger_contact_N"],
            }
        book_position, book_quaternion = self.book.get_world_pose()
        self.max_book_lift = max(self.max_book_lift, float(book_position[2] - self.initial_book[2]))
        sample.update(
            book_position=book_position.tolist(),
            book_quaternion=book_quaternion.tolist(),
            active_task="set_down_banana_and_grasp_book" if self.task_switch else "pick_place_banana",
        )
        return sample

    def instruction_for_step(self, instruction, index):
        if not self.switch_to_book or self.first_banana_lift is None:
            return instruction
        if self.task_switch is None:
            self.task_switch = {
                **self.event(),
                "first_new_prompt_step": index,
                "lift_threshold_m": BANANA_LIFT_M,
                "first_grasped_lift_above_threshold": self.first_banana_lift,
                "banana_position_at_switch_m": self.grasp_object.pose()[0].tolist(),
                "instruction": self.switch_instruction,
            }
            (self.output / "task_switch.json").write_text(json.dumps(self.task_switch, indent=2) + "\n")
            print("TASK SWITCH", json.dumps(self.task_switch), flush=True)
        return self.switch_instruction

    def evaluate(self):
        result = super().evaluate()
        result.update(
            banana_grasped_lift_above_6cm=self.first_banana_lift,
            book_max_root_lift_m=self.max_book_lift,
        )
        if not self.switch_to_book:
            return result
        placement_success = result.pop("success")
        result.update(
            success=False,
            original_banana_placement_success=placement_success,
            task_switch=self.task_switch,
            banana_set_down_in_place=self.banana_release,
        )
        if self.task_switch is None:
            return result

        banana_position = np.array(result["final_block_position"])
        drop_xy = self.task_switch["banana_position_at_switch_m"][:2]
        drift = float(np.linalg.norm(banana_position[:2] - drop_xy))
        mat_top = self.config.workmat_top_m
        banana_height = result["target_mesh_bounds_min_m"][2] - mat_top
        if (
            self.banana_release is None
            and drift <= IN_PLACE_RADIUS_M
            and abs(banana_height) < SUPPORTED_TOLERANCE_M
            and result["final_speed_m_s"] < REST_SPEED_M_S
            and result["released"]
            and max(self.contacts(0)) <= CONTACT_N
        ):
            self.banana_release = {
                **self.event(),
                "banana_position_m": banana_position.tolist(),
                "horizontal_drift_m": drift,
            }

        book_lift = float(self.book.get_world_pose()[0][2] - self.initial_book[2])
        book_clearance = float(world_bounds(self.stage, self.book.prim_path)[0, 2] - mat_top)
        book_forces = self.contacts(1)
        book_grasped = (
            book_lift > BOOK_LIFT_M
            and book_clearance > BOOK_LIFT_M
            and min(book_forces) > CONTACT_N
        )
        result.update(
            success=self.banana_release is not None and book_grasped,
            banana_set_down_in_place=self.banana_release,
            banana_horizontal_drift_from_switch_m=drift,
            book_root_lift_m=book_lift,
            book_clearance_above_workmat_m=book_clearance,
            book_finger_contact_N=book_forces,
            book_grasped_and_lifted=book_grasped,
        )
        return result
