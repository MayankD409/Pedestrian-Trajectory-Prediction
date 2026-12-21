"""Robot-pedestrian collision check for the evaluation script."""

import numpy as np

# Two bodies of radius 0.1 m touch at 0.2 m: the threshold TrajNet++ uses for
# its collision metric (person_radius=0.1, distance <= 2 * person_radius).
DEFAULT_COLLISION_DIST = 0.2


def check_collision(robot_future, peds_future, collision_dist=DEFAULT_COLLISION_DIST):
    """Return True if any pedestrian comes within `collision_dist` metres of
    the robot at the same time step.

    robot_future: (steps, 2) robot positions over the prediction horizon.
    peds_future: (steps, pedestrians, 2) pedestrian positions, same frame and steps.
    """
    robot = np.asarray(robot_future, dtype=float)
    peds = np.asarray(peds_future, dtype=float)
    if robot.ndim != 2 or robot.shape[1] != 2:
        raise ValueError(f"robot_future must be (steps, 2), got {robot.shape}")
    if peds.ndim != 3 or peds.shape[2] != 2:
        raise ValueError(f"peds_future must be (steps, pedestrians, 2), got {peds.shape}")
    if robot.shape[0] != peds.shape[0]:
        raise ValueError(
            f"robot and pedestrians must cover the same steps, got {robot.shape[0]} and {peds.shape[0]}")
    distances = np.linalg.norm(peds - robot[:, None, :], axis=2)  # (steps, pedestrians)
    return bool((distances <= collision_dist).any())
