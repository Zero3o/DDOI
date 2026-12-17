from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


from gym import utils
from envs.humanoid.humanoid_base import HumanoidBaseEnv

class HumanoidEnv(HumanoidBaseEnv, utils.EzPickle):
    def __init__(self,
                 obj_range=.5, goal_radius_min=1.0, goal_radius_max=2.0,
                 goal_angle=10., distance_threshold=0.2):
        HumanoidBaseEnv.__init__(self,
                             obj_range=obj_range,
                             goal_radius_min=goal_radius_min, goal_radius_max=goal_radius_max,
                             goal_angle=goal_angle, distance_threshold=distance_threshold,
                             )
        utils.EzPickle.__init__(self)