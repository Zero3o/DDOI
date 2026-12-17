# Copyright 2019 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified by the DDOI authors, 2026.
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os

import numpy as np
from gym.envs.mujoco import mujoco_env

from envs.utils import goal_distance

import mujoco_py

_STAND_HEIGHT_LOWER_BOUND = 1.3
_STAND_HEIGHT_UPPER_BOUND = 2.0

# The goal post is a solid body sitting on the goal, so skill discovery, which
# has no goal to reach, pushes the goal this far out of the arena.
_UNREACHABLE_GOAL_RADIUS = 100.


class HumanoidBaseEnv(mujoco_env.MujocoEnv):

    def __init__(self,
                 distance_threshold=None,
                 obj_range=None,
                 goal_radius_min=None, goal_radius_max=None, goal_angle=None
                 ):
        self.distance_threshold = distance_threshold
        self.obj_range = obj_range
        self.goal_radius_min = goal_radius_min
        self.goal_radius_max = goal_radius_max
        self.goal_angle = goal_angle

        self.goal = np.array([0, 0, 0])
        # the task is assigned by set_task_assigned once skill discovery ends
        self.task_assigned = False
        self.object_name = 'object'

        assets_path = os.path.join(os.path.dirname(__file__), 'assets')
        robot_model = mujoco_py.load_model_from_path(
            os.path.abspath(os.path.join(assets_path, 'humanoid_robot.xml')))
        self._robot_nq, self._robot_nv = robot_model.nq, robot_model.nv

        model_path = os.path.abspath(os.path.join(assets_path, 'humanoid.xml'))
        mujoco_env.MujocoEnv.__init__(self, model_path, 5)

    def _get_obs(self):
        data = self.sim.data

        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        # robot
        trunk_pos = data.get_body_xpos("torso").copy()
        trunk_rot = data.get_body_xquat("torso").copy()
        trunk_velp = data.get_body_xvelp("torso").copy() * dt
        trunk_velr = data.get_body_xvelr("torso").copy() * dt
        # object
        object_pos = data.get_body_xpos(self.object_name).copy()
        object_velp = data.get_body_xvelp(self.object_name) * dt
        object_rel_pos = trunk_pos - object_pos
        qpos = np.array([data.get_joint_qpos(jnt) for jnt in self.joints])
        qvel = np.array([data.get_joint_qvel(jnt) for jnt in self.joints])

        obs = (np.concatenate([
             object_pos.ravel(), object_velp.ravel(),
             object_rel_pos.ravel(),
             trunk_rot.ravel(),
             trunk_velp.ravel(), trunk_velr.ravel(),
             qpos.ravel(), qvel.ravel()
             ]))

        achieved_goal = np.squeeze(object_pos.copy())

        return {
            'observation': obs.copy(),
            'achieved_goal': achieved_goal.copy(),
            'desired_goal': self.goal['object'].copy() if isinstance(self.goal, dict) else self.goal.copy(),
        }

    def compute_reward_low(self):
        reward = 1.0 if self.head_height > _STAND_HEIGHT_LOWER_BOUND and self.torso_upright > 0.8 else 0.0
        return dict(low=reward)

    def compute_reward_high(self, achieved_goal, goal):
        reward = 1.0 if goal_distance(achieved_goal, goal) < self.distance_threshold else 0.0
        return dict(high=reward)

    def step(self, a, render=False):
        self.do_simulation(a, self.frame_skip)
        is_head_height_out_of_range = bool((self.head_height < _STAND_HEIGHT_LOWER_BOUND)
                                           or (self.head_height > _STAND_HEIGHT_UPPER_BOUND))
        done = is_head_height_out_of_range

        obs = self._get_obs()
        achieved_goal = obs['object']['achieved_goal'] if 'object' in obs.keys() else obs['achieved_goal']
        goal_pos = self.goal['object'] if isinstance(self.goal, dict) else self.goal

        reward = dict()
        reward.update(self.compute_reward_low())
        reward.update(self.compute_reward_high(achieved_goal, goal_pos))

        info = {
            'is_success': self._is_success(achieved_goal, goal_pos)
        }

        return obs, reward, done, info

    def reset_model(self):
        noise_q, noise_v = np.zeros_like(self.init_qpos), np.zeros_like(self.init_qvel)
        noise_q[:self._robot_nq] = np.random.uniform(low=-0.01, high=0.01, size=self._robot_nq)
        noise_v[:self._robot_nv] = np.random.uniform(low=-0.01, high=0.01, size=self._robot_nv)
        self.set_state(
            self.init_qpos + noise_q,
            self.init_qvel + noise_v
        )

        self.sim.forward()
        did_reset_sim = False
        while not did_reset_sim:
            did_reset_sim = self._reset_robot_obj_initial_state()

        self.goal = self._sample_goal()
        # fetch the id and the position of goal_post
        goal_post_id = self.sim.model.body_name2id("goal_post")
        goal_post_pos = self.sim.data.get_body_xpos("goal_post").copy()
        object_pos = self.sim.data.get_body_xpos(self.object_name).copy()
        goal_pos = np.array([self.goal['object'][0], self.goal['object'][1], goal_post_pos[2]]) \
            if isinstance(self.goal, dict) else np.array([self.goal[0], self.goal[1], goal_post_pos[2]])

        # direction vector pointing at the goal
        direction_vector = goal_pos[:2] - object_pos[:2]
        angle_to_goal = np.arctan2(direction_vector[1], direction_vector[0])  # angle in radians

        # Create a quaternion for the calculated angle (yaw rotation)
        goal_orientation = np.array(
            [np.cos(angle_to_goal / 2), 0, 0, np.sin(angle_to_goal / 2)])  # [qw, qx, qy, qz]

        self.sim.model.body_pos[goal_post_id][:2] = goal_pos[:2]  # move in x, y
        self.sim.model.body_quat[goal_post_id] = goal_orientation  # apply the quaternion rotation

        return self._get_obs()

    def set_task_assigned(self, task_assigned):
        self.task_assigned = task_assigned

    def _is_success(self, achieved_goal, desired_goal):
        d = goal_distance(achieved_goal, desired_goal)
        return (d < self.distance_threshold).astype(np.float32)

    def render(self, mode='human', width=500, height=500):
        self._render_callback()
        if mode == 'rgb_array':
            self._get_viewer(mode).render(width, height)
            data = self._get_viewer(mode).read_pixels(width, height, depth=False)
            return data[::-1, :, :]
        elif mode == 'human':
            self._get_viewer(mode).render()

    def _render_callback(self):
        goal_post_left_geom_id = self.sim.model.geom_name2id("goal_post_left_geom")
        goal_post_right_geom_id = self.sim.model.geom_name2id("goal_post_right_geom")
        goal_post_back_geom_id = self.sim.model.geom_name2id("goal_post_back_geom")

        obs = self._get_obs()
        goal_position = self.goal['object'] if isinstance(self.goal, dict) else self.goal
        achieved_goal = obs['object']['achieved_goal'] if 'object' in obs.keys() else obs['achieved_goal']

        success_color, fail_color = [0.1, 0.9, 0.1, 1.0], [1.0, 1.0, 0.0, 1.0]
        if self._is_success(achieved_goal, goal_position):
            self.sim.model.geom_rgba[goal_post_left_geom_id] = success_color  # green
            self.sim.model.geom_rgba[goal_post_right_geom_id] = success_color
            self.sim.model.geom_rgba[goal_post_back_geom_id] = success_color
        else:
            self.sim.model.geom_rgba[goal_post_left_geom_id] = fail_color  # yellow
            self.sim.model.geom_rgba[goal_post_right_geom_id] = fail_color
            self.sim.model.geom_rgba[goal_post_back_geom_id] = fail_color

    def viewer_setup(self):
        object_body_id = self.sim.model.body_name2id(self.object_name)
        lookat = self.sim.data.body_xpos[object_body_id]
        for idx, value in enumerate(lookat):
            self.viewer.cam.lookat[idx] = value
        self.viewer.cam.distance = 7
        self.viewer.cam.azimuth = 0.


    def _reset_robot_obj_initial_state(self):
        sim = self.sim
        obj_robot_rel_angle = self.np_random.uniform(-np.pi, np.pi)

        robot_obj_rel_dir = np.array([np.cos(obj_robot_rel_angle), np.sin(obj_robot_rel_angle)])
        current_obj_xpos = sim.data.get_body_xpos(self.object_name).copy()
        new_robot_qpos = sim.data.get_joint_qpos("robot:root_joint")
        new_robot_qpos[:2] = current_obj_xpos[:2]
        new_robot_qpos[:2] += self.obj_range * robot_obj_rel_dir

        # Calculate the angle the robot should face to look directly at the object
        direction_vector = current_obj_xpos[:2] - new_robot_qpos[:2]  # Vector from robot to object
        angle_to_object = np.arctan2(direction_vector[1], direction_vector[0])

        # Create a quaternion for the calculated angle (yaw rotation)
        new_robot_qpos[3:7] = np.array(
            [np.cos(angle_to_object / 2), 0, 0, np.sin(angle_to_object / 2)])  # [qw, qx, qy, qz]

        sim.data.set_joint_qpos("robot:root_joint", new_robot_qpos)

        sim.forward()
        return True

    def _sample_goal(self):
        # position
        robot_pos = self.sim.data.get_body_xpos('torso')
        object_pos = self.sim.data.get_body_xpos(self.object_name)

        relative_dir = (object_pos - robot_pos)[:2]
        relative_angle = np.arctan2(relative_dir[1], relative_dir[0])

        angle_limit = self.goal_angle / 180 * np.pi
        random_angle = self.np_random.uniform(-angle_limit, angle_limit)

        # new goal_dir
        goal_dir_angle = relative_angle + random_angle
        goal_dir = np.array([np.cos(goal_dir_angle), np.sin(goal_dir_angle)])

        goal_radius = self.np_random.uniform(self.goal_radius_min, self.goal_radius_max)
        if not self.task_assigned:
            goal_radius += _UNREACHABLE_GOAL_RADIUS
        goal = object_pos.copy()
        goal[:2] += goal_radius * goal_dir
        return goal

    @property
    def head_height(self):
        return self.sim.data.get_body_xpos("head").copy()[2]

    @property
    def torso_upright(self):
        torso_id = self.sim.model.body_name2id("torso")
        torso_xmat = self.sim.data.body_xmat[torso_id].copy().reshape(3, 3)
        torso_upright = torso_xmat[2, 2]
        return torso_upright

    @property
    def joints(self):
        return ["abdomen_y", "abdomen_z", "abdomen_x",
                "right_hip_x", "right_hip_z", "right_hip_y",
                "right_knee", "right_ankle_x", "right_ankle_y",
                "left_hip_x", "left_hip_z", "left_hip_y",
                "left_knee", "left_ankle_x", "left_ankle_y",
                "right_shoulder1", "right_shoulder2", "right_elbow",
                "left_shoulder1", "left_shoulder2", "left_elbow"]
