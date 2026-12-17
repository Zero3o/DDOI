import os
import numpy as np
from envs.ant.ant_base import AntBaseEnv
from envs.utils import move_site_to_position
from gym.envs.robotics import rotations
import copy

MODEL_XML_BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), 'assets'))

class AntBoxEnv(AntBaseEnv):
    def __init__(self,
                 obj_range=0.75, goal_radius_min=0.8, goal_radius_max=1.0,
                 goal_angle=45., distance_threshold=0.3,
                 orientation_threshold=0.85,
                 gap_range=(1.2, 1.2),
                 passage_length=4.5,
                 wall_half_length=0.05,
                 wall_half_thickness=0.1,
                 wall_half_height=0.6,
                 start_noise=0.0,
                 start_along_passage_noise=0.3):
        self.orientation_threshold = orientation_threshold
        self.gap_range = tuple(gap_range)
        self.passage_length = float(passage_length)
        self.wall_half_length = float(wall_half_length)
        self.wall_half_thickness = float(wall_half_thickness)
        self.wall_half_height = float(wall_half_height)
        self.start_noise = float(start_noise)
        self.start_along_passage_noise = float(start_along_passage_noise)

        # Passage params placeholders
        self.passage_theta = 0.0
        self.passage_gap = float(0.5 * (self.gap_range[0] + self.gap_range[1]))
        self.passage_center_xy = np.zeros(2)

        initial_qpos = {
            "object:joint": [0.0, 0.0, .25, 0.0, 0.0, 0.0, 1.0],
            "robot:root_joint": [1., 0.0, .75, 0.0, 0.0, 0.0, 1.0]
        }

        object_properties = {
            "name": 'object',
            "shape": 'box',
            "initial_mass": 2.,
            "initial_dim": np.array([0.525, 0.3, 0.3]),
        }

        model_path = os.path.join(MODEL_XML_BASE_PATH, 'ant_box.xml')

        AntBaseEnv.__init__(
            self, model_path=model_path,
            object_properties=object_properties,
            n_substeps=20,
            obj_range=obj_range,
            goal_radius_min=goal_radius_min, goal_radius_max=goal_radius_max,
            goal_angle=goal_angle, distance_threshold=distance_threshold,
            initial_qpos=initial_qpos,
            random_object_robot_rel_initial_xpos=True)

    # ---- passage helpers ----
    def _passage_dir(self):
        return np.array([np.cos(self.passage_theta), np.sin(self.passage_theta)])

    def _passage_normal(self):
        return np.array([-np.sin(self.passage_theta), np.cos(self.passage_theta)])

    def _update_walls(self):
        sim = self.sim
        n = self._passage_normal()
        wall_offset = self.passage_gap / 2.0 + self.wall_half_thickness
        left_xy = self.passage_center_xy + wall_offset * n
        right_xy = self.passage_center_xy - wall_offset * n
        z = self.wall_half_height

        wall_left_id = sim.model.geom_name2id('wall_left')
        wall_right_id = sim.model.geom_name2id('wall_right')
        wall_size = np.array([self.wall_half_length, self.wall_half_thickness, self.wall_half_height])
        sim.model.geom_size[wall_left_id] = wall_size
        sim.model.geom_size[wall_right_id] = wall_size
        sim.model.geom_pos[wall_left_id] = np.array([left_xy[0], left_xy[1], z])
        sim.model.geom_pos[wall_right_id] = np.array([right_xy[0], right_xy[1], z])
        # Rotation about z by passage_theta (w, x, y, z)
        half = self.passage_theta / 2.0
        q = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
        sim.model.geom_quat[wall_left_id] = q
        sim.model.geom_quat[wall_right_id] = q

    def _hide_walls(self):
        """Move walls far out of the arena so they cannot collide with the agent.
        Used during task-agnostic (task_assigned=False) rollouts."""
        sim = self.sim
        wall_left_id = sim.model.geom_name2id('wall_left')
        wall_right_id = sim.model.geom_name2id('wall_right')
        sim.model.geom_pos[wall_left_id] = np.array([0.0, 100.0, self.wall_half_height])
        sim.model.geom_pos[wall_right_id] = np.array([0.0, -100.0, self.wall_half_height])
        sim.model.geom_quat[wall_left_id] = np.array([1.0, 0.0, 0.0, 0.0])
        sim.model.geom_quat[wall_right_id] = np.array([1.0, 0.0, 0.0, 0.0])

    # ---- reset with narrow passage ----
    def _reset_sim(self):
        self._hide_walls()
        result = super()._reset_sim()
        self.passage_theta = 0.0
        self.passage_gap = float(0.5 * (self.gap_range[0] + self.gap_range[1]))
        self.passage_center_xy = np.zeros(2)
        return result

    # ---- goal on the far side of the passage ----
    def _sample_goal(self):
        pos_goal = AntBaseEnv._sample_goal(self)
        target_yaw = self.np_random.uniform(-np.pi, np.pi)

        if self.task_assigned:
            object_pos = self.sim.data.get_body_xpos(self.object_name)
            goal_vec = pos_goal[:2] - object_pos[:2]
            goal_dist = np.linalg.norm(goal_vec)
            goal_dir = goal_vec / goal_dist

            self.passage_theta = np.arctan2(goal_dir[1], goal_dir[0])
            self.passage_gap = float(0.5 * (self.gap_range[0] + self.gap_range[1]))
            self.passage_center_xy = object_pos[:2] + (goal_dist * 0.65) * goal_dir
            self._update_walls()

        goal = dict()
        goal['object'] = np.concatenate([pos_goal, [np.sin(target_yaw), np.cos(target_yaw)]])
        return copy.deepcopy(goal)

    def _is_success(self, achieved_goal, desired_goal):
        pos_dist = np.linalg.norm(achieved_goal[:3] - desired_goal[:3])
        return float(pos_dist < self.distance_threshold)

    def _get_obs_decomposed(self):
        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        trunk_pos = self.sim.data.get_body_xpos("robot:torso").copy()
        trunk_rot = rotations.mat2euler(self.sim.data.get_body_xmat("robot:torso").copy())
        trunk_velp = self.sim.data.get_body_xvelp("robot:torso").copy() * dt
        trunk_velr = self.sim.data.get_body_xvelr("robot:torso").copy() * dt

        object_pos = self.sim.data.get_body_xpos(self.object_name).copy()
        object_velp = self.sim.data.get_body_xvelp(self.object_name).copy() * dt

        object_xmat = self.sim.data.get_body_xmat(self.object_name).copy().reshape(3, 3)
        box_forward = object_xmat[:, 0].copy()
        box_yaw = np.arctan2(box_forward[1], box_forward[0])

        object_rel_pos = trunk_pos - object_pos
        qpos = np.array([self.sim.data.get_joint_qpos(jnt) for jnt in self.joints])
        qvel = np.array([self.sim.data.get_joint_qvel(jnt) for jnt in self.joints])

        obs_robot = np.concatenate([
            object_rel_pos.ravel(),
            trunk_rot.ravel(), trunk_velp.ravel(), trunk_velr.ravel(),
            qpos.ravel(), qvel.ravel()])

        obs_object_vec = np.concatenate([
            object_pos.ravel(), object_velp.ravel(),
            [np.sin(box_yaw), np.cos(box_yaw)],
        ])

        achieved_goal = np.concatenate([object_pos, [np.sin(box_yaw), np.cos(box_yaw)]])

        obs_object = {
            'observation': obs_object_vec,
            'achieved_goal': achieved_goal,
            'desired_goal': self.goal['object'].copy(),
        }

        obs_dict = {
            'robot': obs_robot,
            'object': obs_object,
        }
        obs_dict['full'] = np.concatenate([obs_object_vec, obs_robot])

        return copy.deepcopy(obs_dict)

    def _render_callback(self):
        goal_pos = self.goal['object'] if isinstance(self.goal, dict) else self.goal
        move_site_to_position(self.sim, 'target', goal_pos[:3])

        if len(goal_pos) >= 5:
            site_id = self.sim.model.site_name2id("target")
            target_yaw = np.arctan2(goal_pos[3], goal_pos[4])
            target_quat = np.array([np.cos(target_yaw / 2), 0, 0, np.sin(target_yaw / 2)])
            self.sim.model.site_quat[site_id] = target_quat

    def _get_obs(self):
        obs_dict = self._get_obs_decomposed()
        return {
            'observation': obs_dict['full'].copy(),
            'achieved_goal': obs_dict['object']['achieved_goal'].copy(),
            'desired_goal': obs_dict['object']['desired_goal'].copy(),
        }
