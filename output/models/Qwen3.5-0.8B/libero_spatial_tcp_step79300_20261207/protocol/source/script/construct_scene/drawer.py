"""A passive tabletop drawer for the local push-closed evaluation."""

import json

from construct_scene.base import BaseTaskScene


class DrawerScene(BaseTaskScene):
    include_tabletop_props = False
    closed_x = 0.0
    initial_opening_m = 0.12
    closed_tolerance_m = 0.005

    def build_task(self):
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        top = self.config.workmat_top_m
        case = self.material("DrawerCase", (0.69, 0.67, 0.63), roughness=0.65)
        wood = self.material("DrawerWood", (0.48, 0.27, 0.12), roughness=0.6)
        front = self.material("DrawerFront", (0.81, 0.78, 0.71), roughness=0.55)
        metal = self.material("DrawerHandle", (0.09, 0.09, 0.09), roughness=0.4)
        # The static carcass encloses the tray with clearance on all four sides.
        for name, z in (("Bottom", 0.006), ("Top", 0.119)):
            self.box("Cabinet/" + name, (0.123, 0, top + z), (0.246, 0.244, 0.012), case)
        for side, y in (("Left", -0.116), ("Right", 0.116)):
            self.box("Cabinet/" + side, (0.123, y, top + 0.062), (0.246, 0.012, 0.100), case)
        self.box("Cabinet/Back", (0.24, 0, top + 0.062), (0.012, 0.22, 0.100), case)

        path = "/World/DrawerTray"
        origin = (self.closed_x - self.initial_opening_m, 0.0, top + 0.062)
        tray = UsdGeom.Xform.Define(self.stage, path)
        tray.AddTranslateOp().Set(Gf.Vec3d(*origin))
        UsdPhysics.RigidBodyAPI.Apply(tray.GetPrim())
        UsdPhysics.MassAPI.Apply(tray.GetPrim()).CreateMassAttr(0.45)
        # Passive resistance keeps the drawer from coasting after the hand releases it.
        PhysxSchema.PhysxRigidBodyAPI.Apply(tray.GetPrim()).CreateLinearDampingAttr(10.0)
        self.box("DrawerTray/Front", (0, 0, 0), (0.012, 0.213, 0.089), front)
        self.box("DrawerTray/Floor", (0.102, 0, -0.035), (0.192, 0.194, 0.008), wood)
        for side, y in (("Left", -0.101), ("Right", 0.101)):
            self.box("DrawerTray/" + side, (0.102, y, 0), (0.192, 0.008, 0.078), wood)
        self.box("DrawerTray/Back", (0.202, 0, 0), (0.008, 0.21, 0.078), wood)
        self.box("DrawerTray/Handle", (-0.014, 0, 0.006), (0.016, 0.08, 0.015), metal)

        # Body 0 is the world. The world and tray anchors coincide at full closure.
        rail = UsdPhysics.PrismaticJoint.Define(self.stage, "/World/DrawerRail")
        rail.CreateBody1Rel().SetTargets([path])
        rail.CreateLocalPos0Attr(Gf.Vec3f(self.closed_x, 0, origin[2]))
        rail.CreateLocalPos1Attr(Gf.Vec3f(0))
        rail.CreateAxisAttr("X")
        rail.CreateLowerLimitAttr(-0.145)
        rail.CreateUpperLimitAttr(0)
        self.drawer = self.world.scene.add(SingleRigidPrim(path, name="drawer_tray"))
        self.contact_targets = [path]

    def opening(self):
        return float(self.closed_x - self.drawer.get_world_pose()[0][0])

    def initialize_task(self):
        self.start_opening = self.opening()
        self.contact_seen = False
        self.peak_contact = 0.0
        self.closed_samples = 0
        layout = {
            "starting_opening_m": self.start_opening,
            "closed_tolerance_m": self.closed_tolerance_m,
            "rail_world_axis": "X",
            "closing_world_direction": "+X",
            "powered": False,
        }
        (self.output / "drawer_layout.json").write_text(json.dumps(layout, indent=2) + "\n")

    def task_sample(self):
        opening = self.opening()
        speed = float(self.drawer.get_linear_velocity()[0])
        forces = self.contacts()
        self.peak_contact = max(self.peak_contact, *forces)
        self.contact_seen |= max(forces) > 0.1
        if abs(opening) <= self.closed_tolerance_m and abs(speed) < 0.01:
            self.closed_samples += 1
        else:
            self.closed_samples = 0
        return {
            "time": self.tick * self.world.get_physics_dt(),
            "drawer_opening_m": opening,
            "drawer_speed_m_s": speed,
            "tcp": self.tcp_matrix()[:3, 3].tolist(),
            "finger_contact_N": forces,
        }

    def evaluate(self):
        opening = self.opening()
        speed = float(self.drawer.get_linear_velocity()[0])
        success = (
            self.start_opening >= 0.10
            and self.contact_seen
            and abs(opening) <= self.closed_tolerance_m
            and abs(speed) < 0.01
            and self.closed_samples >= 15
        )
        return {
            "task": "close_drawer",
            "success": bool(success),
            "initial_opening_m": self.start_opening,
            "final_opening_m": opening,
            "drawer_speed_m_s": speed,
            "robot_drawer_contact_seen": self.contact_seen,
            "peak_finger_contact_N": self.peak_contact,
            "closed_stable_seconds": self.closed_samples / 15,
            "closed_tolerance_m": self.closed_tolerance_m,
            "rail_drive_enabled": False,
            "object_poses_sent_to_vlm": False,
        }
