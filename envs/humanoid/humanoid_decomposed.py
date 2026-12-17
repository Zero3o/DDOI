from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


from gym import utils
import numpy as np
import copy
from envs.humanoid.humanoid_base import HumanoidBaseEnv

class DecomposedHumanoidEnv(HumanoidBaseEnv, utils.EzPickle):
    def __init__(self,
                 obj_range=.5, goal_radius_min=1.0, goal_radius_max=2.0,
                 goal_angle=10., distance_threshold=0.2):
        HumanoidBaseEnv.__init__(self,
                                obj_range=obj_range,
                                goal_radius_min=goal_radius_min, goal_radius_max=goal_radius_max,
                                goal_angle=goal_angle, distance_threshold=distance_threshold,
                                )
        utils.EzPickle.__init__(self)

    def _get_obs(self):
        obs = HumanoidBaseEnv._get_obs(self)
        obs_object = {
            'observation': obs['observation'][:6].copy(),  # object state
            'achieved_goal': obs['achieved_goal'],
            'desired_goal': obs['desired_goal']
        }
        obs_robot = obs['observation'][6:].copy()  # robot state
        obs_dict = {
            'robot': obs_robot,
            'object': obs_object,
            'full': obs['observation'].copy()
        }

        return copy.deepcopy(obs_dict)

    def _sample_goal(self):
        goal = dict()
        goal['object'] = HumanoidBaseEnv._sample_goal(self)
        return copy.deepcopy(goal)
