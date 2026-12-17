import math
import copy
import os
import numpy as np

from gym.envs.robotics import rotations, robot_env, utils
from gym.utils import EzPickle

from gym import error, spaces
from envs.utils import goal_distance, move_site_to_position

try:
    import mujoco_py
except ImportError as e:
    raise error.DependencyNotInstalled(
        "{}. (HINT: you need to install mujoco_py, and also perform the setup instructions here: https://github.com/openai/mujoco-py/.)".format(
            e))
_STAND_TORSO_LOWER_BOUND = 0.2
_STAND_TORSO_UPPER_BOUND = 1.0


class AntBaseEnv(robot_env.RobotEnv, EzPickle):
    def __init__(
            self, model_path, n_substeps,
            obj_range, goal_radius_min, goal_radius_max, goal_angle,
            distance_threshold, initial_qpos,
            object_properties=None,
            random_object_robot_rel_initial_xpos=False,
    ):
        self.object_properties = object_properties
        self.obj_range = obj_range
        self.goal_radius_min = goal_radius_min
        self.goal_radius_max = goal_radius_max
        self.goal_angle = goal_angle
        self.distance_threshold = distance_threshold
        self.initial_qpos = initial_qpos
        self.random_object_robot_rel_initial_xpos = random_object_robot_rel_initial_xpos

        # the task is assigned by set_task_assigned once skill discovery ends
        self.task_assigned = False

        if not model_path.startswith('/'):
            model_path = os.path.join(os.path.dirname(__file__), 'assets', model_path)
        if not os.path.exists(model_path):
            raise IOError('File {} does not exist'.format(model_path))

        model = mujoco_py.load_model_from_path(model_path)
        self.sim = mujoco_py.MjSim(model, nsubsteps=n_substeps)
        self.viewer = None
        self._viewers = {}

        self.metadata = {
            'render.modes': ['human', 'rgb_array'],
            'video.frames_per_second': int(np.round(1.0 / self.dt))
        }

        self.seed()
        self._env_setup(initial_qpos=initial_qpos)
        self.initial_state = copy.deepcopy(self.sim.get_state())
        self.goal = self._sample_goal()

        bounds = self.sim.model.actuator_ctrlrange.copy().astype(np.float32)
        low, high = bounds.T
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.init_qpos = self.sim.data.qpos.ravel().copy()
        self.init_qvel = self.sim.data.qvel.ravel().copy()

        EzPickle.__init__(self)

    def compute_reward_low(self):
        reward = 1.0 if self.torso_height < _STAND_TORSO_UPPER_BOUND and self.torso_height > _STAND_TORSO_LOWER_BOUND and self.torso_upright > 0.8 else 0.0
        return dict(low=reward)

    def compute_reward_high(self, achieved_goal, goal):
        dist_goal = goal_distance(achieved_goal, goal)
        reward = 1.0 if dist_goal < self.distance_threshold else 0.0
        return dict(high=reward)

    def step(self, action):
        self._set_action(action)
        self.sim.step()
        self._step_callback()
        obs = self._get_obs()

        achieved_goal = obs['object']['achieved_goal'] if 'object' in obs else obs['achieved_goal']
        goal = self.goal['object'] if isinstance(self.goal, dict) else self.goal

        done = False

        info = {
            'is_success': self._is_success(achieved_goal, goal),
        }
        reward = dict()
        reward_low_dict = self.compute_reward_low()
        reward_high_dict = self.compute_reward_high(achieved_goal, goal)
        reward.update(reward_low_dict)
        reward.update(reward_high_dict)

        return obs, copy.deepcopy(reward), done, info

    def _step_callback(self):
        pass

    def _set_action(self, action):
        assert action.shape == (8,)
        action = action.copy()
        utils.ctrl_set_action(self.sim, action)

    def _get_obs(self):
        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        torso_pos = self.sim.data.get_body_xpos('robot:torso').copy()
        torso_rot = rotations.mat2euler(self.sim.data.get_body_xmat("robot:torso").copy())
        torso_velp = self.sim.data.get_body_xvelp('robot:torso') * dt
        torso_velr = self.sim.data.get_body_xvelr('robot:torso') * dt
        # position
        object_pos = self.sim.data.get_body_xpos(self.object_name).copy()
        # velocities
        object_velp = self.sim.data.get_body_xvelp(self.object_name) * dt
        object_velr = self.sim.data.get_body_xvelr(self.object_name) * dt
        object_rel_pos = torso_pos - object_pos

        achieved_goal = np.squeeze(object_pos.copy())

        qpos = np.array([self.sim.data.get_joint_qpos(jnt) for jnt in self.joints])
        qvel = np.array([self.sim.data.get_joint_qvel(jnt) for jnt in self.joints])

        obs = np.concatenate(
            [object_pos.ravel(), object_velp.ravel(),
             object_rel_pos.ravel(),
             torso_rot.ravel(), torso_velp.ravel(), torso_velr.ravel(),
             qpos.ravel(), qvel.ravel()
             ])

        return {
            'observation': obs.copy(),
            'achieved_goal': achieved_goal.copy(),
            'desired_goal': self.goal.copy(),
        }

    def _viewer_setup(self):
        torso_body_id = self.sim.model.body_name2id('robot:torso')
        lookat = self.sim.data.body_xpos[torso_body_id]

        object_body_id = self.sim.model.body_name2id('object')
        object_pos = self.sim.data.body_xpos[object_body_id]
        torso_pos = self.sim.data.body_xpos[torso_body_id]

        direction_vec = object_pos - torso_pos

        # vector perpendicular to direction_vec
        up_vec = np.array([0, 0, 1])
        perpendicular_vec = np.cross(direction_vec, up_vec)
        perpendicular_vec /= np.linalg.norm(perpendicular_vec)  # normalize to a unit vector

        # azimuth of the perpendicular vector
        azimuth = np.degrees(np.arctan2(perpendicular_vec[1], perpendicular_vec[0]))
        elevation = -25.0

        # point the camera lookat at torso_pos
        for idx, value in enumerate(lookat):
            self.viewer.cam.lookat[idx] = value

        # shared camera settings
        self.viewer.cam.distance = 5.0
        self.viewer.cam.azimuth = azimuth
        self.viewer.cam.elevation = elevation

    def _render_callback(self):
        sim = self.sim
        site_id = sim.model.site_name2id("target")
        sim.model.site_size[site_id] = self.object_dim

        obs = self._get_obs()
        achieved_goal = obs['object']['achieved_goal'] if 'object' in obs else obs['achieved_goal']
        desired_goal = obs['object']['desired_goal'] if 'object' in obs else obs['desired_goal']
        if self._is_success(achieved_goal, desired_goal):
            sim.model.site_rgba[site_id] = [0, 1, 0, 0.5]
        else:
            sim.model.site_rgba[site_id] = [0, 0, 1, 0.3]

        move_site_to_position(self.sim, 'target', self.goal['object'] if isinstance(self.goal, dict) else self.goal)

    def set_task_assigned(self, task_assigned):
        self.task_assigned = task_assigned

    def reset(self):
        did_reset_sim = False
        while not did_reset_sim:
            did_reset_sim = self._reset_sim()
        self.goal = self._sample_goal().copy()
        obs = self._get_obs()
        return obs

    def _reset_sim(self):

        sim = self.sim
        sim.data.qpos[:15] = self.sim.model.numeric_data

        sim.forward()

        # Randomize start position of object.
        body_id = sim.model.body_name2id(self.object_name)
        geom_id = sim.model.geom_name2id(self.object_name + ":geom")

        new_mass = self.object_properties["initial_mass"]
        new_dim = self.object_properties["initial_dim"]

        # set object properties; a MuJoCo size is a radius or a half-extent
        if self.object_properties["shape"] == "sphere":
            r = new_dim[0]
            inertia = (2 / 5) * new_mass * r ** 2 * np.array([1, 1, 1])
        elif self.object_properties["shape"] == "box":
            w, h, d = 2 * new_dim
            inertia = (1 / 12) * new_mass * np.array([h ** 2 + d ** 2, w ** 2 + d ** 2, w ** 2 + h ** 2])
        else:
            assert False, "Unknown shape"
        self.object_dim = new_dim.copy() if self.object_properties["shape"] == "box" \
                    else new_dim[0] * np.array([1, 1, 1])
        self.object_mass = np.array([new_mass])
        new_object_qpos = self.initial_qpos[self.object_name + ":joint"].copy()
        new_object_qpos[2] = new_dim[2] if self.object_properties["shape"] == "box" \
                    else new_dim[0]
        sim.data.set_joint_qpos(self.object_name + ":joint", new_object_qpos)

        sim.model.body_mass[body_id] = new_mass
        sim.model.body_inertia[body_id] = inertia.copy()
        sim.model.geom_size[geom_id] = new_dim.copy() if self.object_properties["shape"] == "box" else new_dim[0]
        self.sim.forward()

        if self.random_object_robot_rel_initial_xpos:
            object_agent_rel_angle = self.np_random.uniform(-np.pi, np.pi)
        else:
            object_agent_rel_angle = 0

        robot_obj_rel_dir = np.array([np.cos(object_agent_rel_angle), np.sin(object_agent_rel_angle)])
        current_robot_xpos = sim.data.get_body_xpos(self.object_name).copy()
        new_robot_qpos = self.initial_qpos["robot:root_joint"].copy()
        new_robot_qpos[:2] = current_robot_xpos[:2]
        new_robot_qpos[:2] += (self.obj_range + np.hypot(self.object_dim[0],
                                                         self.object_dim[1]) / 2) * robot_obj_rel_dir
        sim.data.set_joint_qpos("robot:root_joint", new_robot_qpos)
        self.sim.forward()

        sim.data.qpos[:3] += np.random.uniform(size=3, low=-.1, high=.1)  # position (x, y, z)
        sim.data.qpos[7:15] += np.random.uniform(size=8, low=-.1, high=.1)  # joint positions

        self.sim.forward()

        for _ in range(10):
            sim.step()

        self.initial_torso_xpos = sim.data.get_body_xpos('robot:torso').copy()
        return True

    def __reset_robot(self):
        qpos = self.init_qpos.copy()
        qvel = self.init_qvel.copy()
        # perturb the robot pose
        qpos[:15] = self.init_qpos[:15].copy() + np.random.uniform(size=15, low=-.1, high=.1)
        qpos[3:7] = self.init_qpos[3:7].copy()

        self.__set_state(qpos, qvel)
        self.sim.forward()

    def __set_state(self, qpos, qvel):
        assert qpos.shape == (self.sim.model.nq,) and qvel.shape == (self.sim.model.nv,)
        old_state = self.sim.get_state()
        new_state = mujoco_py.MjSimState(old_state.time, qpos, qvel,
                                         old_state.act, old_state.udd_state)
        self.sim.set_state(new_state)

    def _sample_goal(self):
        # position
        robot_pos = self.sim.data.get_body_xpos('robot:torso')
        object_pos = self.sim.data.get_body_xpos('object')

        relative_dir = (object_pos - robot_pos)[:2]
        relative_angle = np.arctan2(relative_dir[1], relative_dir[0])

        angle_limit = self.goal_angle / 180 * np.pi
        random_angle = self.np_random.uniform(-angle_limit, angle_limit)

        # new goal_dir
        goal_dir_angle = relative_angle + random_angle
        goal_dir = np.array([np.cos(goal_dir_angle), np.sin(goal_dir_angle)])

        goal_radius = self.np_random.uniform(self.goal_radius_min, self.goal_radius_max)
        goal = object_pos.copy()
        goal[:2] += goal_radius * goal_dir
        goal[2] = self.object_dim[2]

        return goal.copy()

    def _is_success(self, achieved_goal, desired_goal):
        d = goal_distance(achieved_goal, desired_goal)
        return (d < self.distance_threshold).astype(np.float32)

    def _env_setup(self, initial_qpos):
        sim = self.sim

        for name, value in initial_qpos.items():
            sim.data.set_joint_qpos(name, value)
        sim.forward()

        self.object_name = self.object_properties['name']

        body_id = sim.model.body_name2id(self.object_name)
        geom_id = sim.model.geom_name2id(self.object_name + ":geom")

        sim.model.body_mass[body_id] = self.object_properties["initial_mass"]
        sim.model.geom_size[geom_id] = self.object_properties["initial_dim"].copy() if self.object_properties["shape"] == "box" \
            else self.object_properties["initial_dim"][0]
        sim.forward()
        for _ in range(10):
            sim.step()

        # Extract information for sampling goals.
        self.initial_torso_xpos = sim.data.get_body_xpos('robot:torso').copy()
        self.object_mass = sim.model.body_mass[body_id]
        self.object_dim = sim.model.geom_size[geom_id].copy() if self.object_properties["shape"] == "box" \
                                else sim.model.geom_size[geom_id].copy() * np.ones_like(self.object_properties["initial_dim"])
        self.height_offset = sim.data.get_body_xpos(self.object_name)[2]
        self.obj_init_xpos = sim.data.get_joint_qpos(self.object_name + ":joint").copy()[:3]

    def render(self, mode='human', width=500, height=500):
        self._render_callback()
        if mode == 'rgb_array':
            self._get_viewer(mode).render(width, height)
            data = self._get_viewer(mode).read_pixels(width, height, depth=False)
            return data[::-1, :, :]
        elif mode == 'human':
            self._get_viewer(mode).render()

    def _get_pos(self, name):
        if name in self.sim.model.body_names:
            return self.sim.data.get_body_xpos(name).copy()
        if name in self.sim.model.geom_names:
            return self.sim.data.get_geom_xpos(name).copy()
        if name in self.sim.model.site_names:
            return self.sim.data.get_site_xpos(name).copy()
        raise ValueError

    @property
    def torso_height(self):
        return self.sim.data.get_body_xpos("robot:torso").copy()[2]

    @property
    def torso_upright(self):
        torso_id = self.sim.model.body_name2id("robot:torso")
        torso_xmat = self.sim.data.body_xmat[torso_id].copy().reshape(3, 3)
        torso_upright = torso_xmat[2, 2]
        return torso_upright

    @property
    def joints(self):
        return ["robot:hip_4_joint", "robot:calf_4_joint",
                "robot:hip_1_joint", "robot:calf_1_joint",
                "robot:hip_2_joint", "robot:calf_2_joint",
                "robot:hip_3_joint", "robot:calf_3_joint"]
