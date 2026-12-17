"""Shared tabletop footprints for the three simulated props, in base coordinates."""
import numpy as np

CENTER = np.array([-.410, -.015])
HALF = np.array([.150, .200])
# Local XY bounds of the visible meshes, including the banana tips and carrot leaves.
BOUNDS = {
    'banana': ((-.116, -.021), (.091, .077)),
    'carrot': ((-.082, -.023), (.147, .023)),
    'lemon': ((-.044, -.031), (.044, .031)),
}
# The gripper approaches across local Y. Leave the finger sweep clear on both sides.
JAW = ((-.026, -.065), (.039, .065))


def rectangles(name, xy, yaw):
    """Return oriented prop and gripper rectangles for a batch of placements."""
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)
    boxes = []
    for lower, upper in (BOUNDS[name], JAW):
        middle = (np.array(lower)+upper)/2
        half = (np.array(upper)-lower)/2
        boxes.append((xy+middle@axes, axes, half))
    return boxes


def separate(box, other):
    """Separating axis test against one existing rectangle, with 9 mm for settling."""
    center, axes, half = box
    pos, basis, size = other
    delta = center-pos
    projections = np.abs(axes@basis.T)
    here = np.abs((axes@delta[..., None])[..., 0]) > half+projections@size+.009
    there = np.abs(delta@basis.T) > size+half@projections+.009
    return here.any(axis=-1) | there.any(axis=-1)


def sample(rng, name, occupied):
    """Sample reachable poses; keep the whole prop on the mat, including after refill."""
    # Use the symmetry of the parallel jaws to allow both ends to face either way.
    count = 1024
    wrist = rng.uniform(-1., 1., count)
    yaw = wrist + rng.integers(2, size=count)*np.pi
    # Propose body origins from the range that fits the rotated mesh in the mat.
    offset, axes, half = rectangles(name, np.zeros(2), yaw)[0]
    margin = HALF-.007-half@np.abs(axes)
    xy = CENTER-offset+rng.uniform(-1, 1, (count, 2))*margin
    prop, jaw = rectangles(name, xy, yaw)
    center, axes, half = prop
    valid = (np.abs(center-CENTER)+half@np.abs(axes) <= HALF-.007).all(axis=-1)
    bearing = np.arctan2(-xy[:, 1], -xy[:, 0])
    valid &= (np.abs(wrist-bearing) < .61) & (np.linalg.norm(xy, axis=1) < .477)
    valid &= xy[:, 0] < -.315
    for other, pose in occupied.items():
        if other == name:
            continue
        body, grip = rectangles(other, pose[:2], pose[2])
        valid &= separate(prop, body) & separate(jaw, body) & separate(prop, grip)
    indices = np.flatnonzero(valid)
    if indices.size:
        if name in occupied:
            # Prefer genuinely new locations when replenishing a crowded mat.
            changes = np.linalg.norm(xy[indices]-occupied[name][:2], axis=1)
            i = indices[np.argmax(np.minimum(changes, .075))]
        else:
            i = indices[0]
        return np.array([*xy[i], yaw[i]])
    return None
