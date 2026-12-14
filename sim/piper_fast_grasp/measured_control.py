"""Measured-state differential IK and the 50 Hz position-command limiter."""
import numpy as np

PERIOD = .02
LIFT_HEIGHT = .20
HOLD_SECONDS = 1.
MAX_V = np.array([.40]*7+[.050])   # rad/s, gripper m/s
MAX_A = np.array([5.]*7+[.60])     # rad/s², gripper m/s²


def measured_waypoint(env, action, q, width):
    import mujoco

    ref = env.reference
    ref.qpos[env.qa] = q
    ref.qpos[env.fingers] = [width/2, -width/2]
    mujoco.mj_forward(env.model, ref)
    tip = ref.site_xpos[env.tip].copy()
    jaw = 2*env._command(action)
    dq = ref.qpos[env.qa] - q
    dw = np.clip(jaw-width, -.16*PERIOD, .16*PERIOD)
    scale = min(1., .012/max(1e-9, max(abs(dq))), .002/max(1e-9, abs(dw)))
    goal = np.r_[q + dq*scale, width + dw*scale]
    return goal, tip


def slew(desired, ref, previous_velocity, dt):
    # Leave enough distance to brake on the following discrete samples.
    distance = desired-ref
    brake = np.sqrt((MAX_A*dt/2)**2 + 2*MAX_A*abs(distance)) - MAX_A*dt/2
    speed_fraction = min(1., min((MAX_V*dt)/np.maximum(abs(distance), 1e-12)))
    wanted = np.sign(distance)*np.minimum(abs(distance)*speed_fraction/dt, brake)
    velocity = previous_velocity + np.clip(wanted-previous_velocity, -MAX_A*dt, MAX_A*dt)
    target = ref+velocity*dt
    return target, velocity
