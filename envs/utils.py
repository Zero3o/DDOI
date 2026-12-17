"""Shared helpers for the DDOI environments."""
import numpy as np


def goal_distance(goal_a, goal_b):
    assert goal_a.shape == goal_b.shape
    return np.linalg.norm(goal_a - goal_b, axis=-1)


def move_site_to_position(sim, site_name, target_xpos):
    """
    Move the specified site to the target position in world coordinates.

    Args:
    sim: MjSim object, the simulation instance.
    site_name: str, the name of the site to move.
    target_xpos: numpy array, shape (3,), the target position in world coordinates.
    """
    site_id = sim.model.site_name2id(site_name)
    parent_body_id = sim.model.site_bodyid[site_id]

    # Get the parent's position and rotation matrix
    parent_body_xpos = sim.data.body_xpos[parent_body_id]
    parent_body_xmat = sim.data.body_xmat[parent_body_id].reshape(3, 3)

    # Calculate the relative position in the local frame of the parent body
    relative_position_world = target_xpos - parent_body_xpos
    relative_position_local = np.dot(parent_body_xmat.T, relative_position_world)

    # Update the site's position
    sim.model.site_pos[site_id] = relative_position_local
    sim.forward()
