import os
from envs.ant.ant_base import AntBaseEnv
import numpy as np

MODEL_XML_BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "assets"))

class AntEnv(AntBaseEnv):
    def __init__(self,
                 obj_range=1., goal_radius_min=0.3, goal_radius_max=1.0,
                 goal_angle=45., distance_threshold=0.2):
        initial_qpos = {
            "object:joint": [0.0, 0.0, .25, 0.0, 0.0, 0.0, 1.0],  # object free joint
            "robot:root_joint": [1., 0.0, .75, 0.0, 0.0, 0.0, 1.0]
        }
        model_path = os.path.join(MODEL_XML_BASE_PATH, 'ant.xml')
        object_properties = {
            "name": 'object',
            "shape": 'sphere',
            "initial_mass": 20,
            "initial_dim": np.array([0.25, 0.25, 0.25]),
        }

        AntBaseEnv.__init__(
            self, model_path=model_path, object_properties=object_properties,
            n_substeps=20,
            obj_range=obj_range,
            goal_radius_min=goal_radius_min, goal_radius_max=goal_radius_max,
            goal_angle=goal_angle, distance_threshold=distance_threshold,
            initial_qpos=initial_qpos,
            random_object_robot_rel_initial_xpos=True)