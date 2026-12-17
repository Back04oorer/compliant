"""Shared Student waypoint checks, independent of ROS and camera imports."""
import mujoco
import numpy as np

from .measured_control import LIFT_HEIGHT

TOPCAM_SCENE = "d435-right-20261214"


class StudentChecks:
    """Observation, task and joint bounds shared by MIT and JS."""

    scene_name = None

    @staticmethod
    def _check_legacy_descent(pose, tips):
        for tip in np.atleast_2d(tips):
            lateral = np.linalg.norm(tip[:2] - pose[:2])
            height = tip[2] - pose[2]
            if lateral > .025 and height < .035:
                raise ValueError(f"下探偏离方块，横向差 {lateral*1000:.0f} mm，"
                                 f"夹爪高出方块中心 {height*1000:.0f} mm")

    def check(self, state, pose, target, tips, area, anchor):
        if self.scene_name != TOPCAM_SCENE or self.control_hz != 100:
            self._check_legacy_descent(pose, tips)
        q = np.array(state.q)
        if anchor is None:
            errors = abs(q - self.env.start_joints)
            if max(errors) > .18:
                j = int(errors.argmax())
                raise ValueError(f"请重新从 tui → 5 移动到训练起始姿态。J{j+1} 实测 {np.degrees(q[j]):.1f}°，目标 {np.degrees(self.env.start_joints[j]):.1f}°")
            if not .060 <= state.width <= .100:
                raise ValueError("起始夹爪开度须为 60–100 mm（训练值 76 mm）")
            if np.any(abs(pose[:2]-area.center[:2]) > area.half_span) or abs(pose[2]-area.center[2]) > .018:
                raise ValueError("请把方块放在桌面黄框中")
        elif not getattr(self, "mit", False):
            ceiling = (LIFT_HEIGHT if self.policy_holds else .020) + .045
            if np.linalg.norm(pose[:2]-anchor[:2]) > .045 or not -.018 <= pose[2]-anchor[2] <= ceiling:
                raise ValueError(f"已到本次方块位移边界（横向 45 mm，抬升 {ceiling*1000:.0f} mm）")
        lo, hi = self.env.limits
        if np.any(np.minimum(q, target[:7]) < lo) or np.any(np.maximum(q, target[:7]) > hi):
            raise ValueError("关节超出模型限位")
        if not np.isfinite(state.qd).all():
            raise ValueError("关节速度反馈无效")


class StudentGuard(StudentChecks):
    """JS additionally checks contacts along its interpolated waypoints."""

    def check(self, state, pose, target, tips, area, anchor):
        super().check(state, pose, target, tips, area, anchor)
        for contact in self.env.reference.contact:
            pair = {contact.geom1, contact.geom2}
            if self.env.table in pair and self.env.box not in pair:
                raise ValueError("预计机器人几何体接触桌面")
        if max(map(abs, state.qd)) > (self.env.joint_speed if self.timed else .55):
            raise ValueError("关节速度过高")

    def check_segment(self, state, pose, target, area, anchor):
        env = self.env
        ref = env.reference
        start = np.r_[state.q, state.width]
        ref.joint("box_free").qpos[:] = pose
        tips = []
        count = max(1, int(np.ceil(max(abs(target-start))/.005)))
        for t in np.linspace(0, 1, count+1):
            point = start+t*(target-start)
            ref.qpos[env.qa] = point[:7]
            ref.qpos[env.fingers] = [point[7]/2, -point[7]/2]
            mujoco.mj_forward(env.model, ref)
            tip = ref.site_xpos[env.tip].copy()
            self.check(state, pose, point, tip, area, anchor)
            for c in ref.contact:
                if env.box in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == env.box else c.geom1
                    if other not in (env.table, *env.pads):
                        raise ValueError("预计机械臂非指面部位接触方块")
            tips.append(tip)
        return np.stack((tips[0], tips[-1]))
