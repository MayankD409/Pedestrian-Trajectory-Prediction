"""Robot-pedestrian collision check used by the evaluation script."""

import numpy as np
import pytest

from collision import check_collision


def collides(robot_future, peds_future, **kwargs):
    return check_collision(robot_future, peds_future, **kwargs)


def still(point, steps=12):
    """Someone standing at `point` for `steps` steps: (steps, 2)."""
    return np.tile(np.asarray(point, dtype=float), (steps, 1))


def walk(start, velocity, steps=12):
    """Constant-velocity path: (steps, 2)."""
    return np.asarray(start, dtype=float) + np.outer(np.arange(steps), velocity)


def test_a_pedestrian_reaching_the_robot_collides():
    robot = still([0.0, 0.0])
    peds = np.stack([walk([-5.0, 3.0], [0.0, 0.1]),    # far away
                     walk([-2.5, 0.0], [0.5, 0.0])],   # at the origin at step 5
                    axis=1)
    assert collides(robot, peds)


def test_paths_that_stay_apart_do_not_collide():
    robot = walk([0.0, 0.0], [0.4, 0.0])
    peds = np.stack([walk([0.0, 1.0], [0.4, 0.0]),     # side by side, 1 m away
                     walk([10.0, -3.0], [-0.4, 0.0])],
                    axis=1)
    assert not collides(robot, peds)


def test_a_near_miss_is_not_a_collision():
    assert not collides(still([0.0, 0.0]), still([0.25, 0.0])[:, None, :])


def test_the_threshold_is_inclusive():
    # TrajNet++ counts a collision at a distance of 2 * 0.1 m or less.
    assert collides(still([0.0, 0.0]), still([0.2, 0.0])[:, None, :])


def test_the_threshold_can_be_set():
    peds = still([0.5, 0.0])[:, None, :]
    assert collides(still([0.0, 0.0]), peds, collision_dist=0.6)
    assert not collides(still([0.0, 0.0]), peds, collision_dist=0.4)


def test_the_same_place_at_different_times_is_not_a_collision():
    robot = walk([0.0, 0.0], [1.0, 0.0])       # reaches (5, 0) at step 5
    ped = walk([5.0, 0.0], [0.0, 1.0])         # leaves (5, 0) at step 0
    assert not collides(robot, ped[:, None, :])


def test_horizons_must_match():
    with pytest.raises(ValueError, match="steps"):
        collides(still([0.0, 0.0], steps=12), still([0.0, 0.0], steps=11)[:, None, :])
