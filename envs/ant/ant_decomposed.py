import copy
import os
import numpy as np

from gym.envs.robotics import rotations

from envs.ant.ant_base import AntBaseEnv

MODEL_XML_BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "assets"))

class DecomposedAntEnv(AntBaseEnv):
    def __init__(self,
                 obj_range=1., goal_radius_min=0.3, goal_radius_max=1.0,
                 goal_angle=45., distance_threshold=0.2):
        initial_qpos = {
            "object:joint": [0.0, 0.0, .25, 0.0, 0.0, 0.0, 1.0],
            "robot:root_joint": [1., 0.0, .75, 0.0, 0.0, 0.0, 1.0]
        }

        object_properties = {
            "name": 'object',
            "shape": 'sphere',
            "initial_mass": 20.,
            "initial_dim": np.array([0.25, 0.25, 0.25]),
        }
        model_path = os.path.join(MODEL_XML_BASE_PATH, 'ant.xml')
        AntBaseEnv.__init__(
            self, model_path=model_path, object_properties=object_properties,
            n_substeps=20,
            obj_range=obj_range,
            goal_radius_min=goal_radius_min, goal_radius_max=goal_radius_max,
            goal_angle=goal_angle, distance_threshold=distance_threshold,
            initial_qpos=initial_qpos,
            random_object_robot_rel_initial_xpos=True)

    def _sample_goal(self):
        goal = dict()
        goal['object'] = AntBaseEnv._sample_goal(self).copy()
        return copy.deepcopy(goal)

    def _get_obs(self):
        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        trunk_pos = self.sim.data.get_body_xpos("robot:torso").copy()
        trunk_rot = rotations.mat2euler(self.sim.data.get_body_xmat("robot:torso").copy())
        trunk_velp = self.sim.data.get_body_xvelp("robot:torso").copy() * dt
        trunk_velr = self.sim.data.get_body_xvelr("robot:torso").copy() * dt

        object_pos = self.sim.data.get_body_xpos(self.object_name).copy()
        object_velp = self.sim.data.get_body_xvelp(self.object_name).copy() * dt

        object_rel_pos = trunk_pos - object_pos
        qpos = np.array([self.sim.data.get_joint_qpos(jnt) for jnt in self.joints])
        qvel = np.array([self.sim.data.get_joint_qvel(jnt) for jnt in self.joints])

        obs_robot = np.concatenate([object_rel_pos.ravel(),
                                  trunk_rot.ravel(), trunk_velp.ravel(), trunk_velr.ravel(),
                                  qpos.ravel(), qvel.ravel()])

        obs_object = {
            'observation': np.concatenate([object_pos.ravel(), object_velp.ravel()]),  # object properties
            'achieved_goal': np.squeeze(object_pos.copy()),
            'desired_goal': self.goal['object']
        }

        obs_dict = {
            'robot': obs_robot,
            'object': obs_object,
            'full': np.concatenate([obs_object['observation'], obs_robot]),
        }

        return copy.deepcopy(obs_dict)
