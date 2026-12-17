"""MuJoCo environments used in the DDOI paper.

  envs.ant.ant / ant_decomposed                           Ant      (sphere on an open plane)
  envs.ant.ant_box / ant_box_decomposed                   Ant-Box  (box through a narrow passage)
  envs.humanoid.humanoid / humanoid_decomposed            Humanoid (ball towards a goal post)

The *_decomposed variants split the latent skill into an object skill and a robot
skill (DDOI and the x-y prior baselines); the others take a single skill vector
(vanilla CSD / LSD).
"""


import importlib

from gym.wrappers.time_limit import TimeLimit

# Task parameters of Table 2 in the paper; obj_range is the radius of the circle
# the robot starts on. The training scripts expose every one on the command line.
TASK_PARAMS = ('obj_range', 'goal_radius_min', 'goal_radius_max', 'goal_angle',
               'distance_threshold')

TASK_DEFAULTS = {
    'Humanoid': dict(obj_range=0.5, goal_radius_min=1.0, goal_radius_max=2.0,
                     goal_angle=10., distance_threshold=0.2),
    'Ant': dict(obj_range=1.0, goal_radius_min=0.3, goal_radius_max=1.0,
                goal_angle=45., distance_threshold=0.2),
    'AntBox': dict(obj_range=0.75, goal_radius_min=0.8, goal_radius_max=1.0,
                   goal_angle=45., distance_threshold=0.3),
}

_ENV_CLASSES = {
    ('Ant', False): ('envs.ant.ant', 'AntEnv'),
    ('Ant', True): ('envs.ant.ant_decomposed', 'DecomposedAntEnv'),
    ('AntBox', False): ('envs.ant.ant_box', 'AntBoxEnv'),
    ('AntBox', True): ('envs.ant.ant_box_decomposed', 'DecomposedAntBoxEnv'),
    ('Humanoid', False): ('envs.humanoid.humanoid', 'HumanoidEnv'),
    ('Humanoid', True): ('envs.humanoid.humanoid_decomposed', 'DecomposedHumanoidEnv'),
}


def make_env(params, max_episode_steps, decomposed=False):
    """Build one task environment, wrapped in a time limit.

    This is the only place where a task environment is constructed, so the
    training scripts and the HER config cannot drift apart on which task
    parameters they forward.  Reads 'env_name' and the TASK_PARAMS keys from
    `params`; call resolve_task_params() first so none of them are None.
    """
    env_name = params['env_name']
    try:
        module_name, class_name = _ENV_CLASSES[(env_name, bool(decomposed))]
    except KeyError:
        raise ValueError(
            f"unknown env_name {env_name!r}; expected 'Ant', 'AntBox' or 'Humanoid'")
    env_cls = getattr(importlib.import_module(module_name), class_name)

    kwargs = {key: params[key] for key in TASK_PARAMS}
    return TimeLimit(env_cls(**kwargs), max_episode_steps=max_episode_steps)


def resolve_task_params(params):
    """Replace every task parameter left unset on the command line by the
    default of the environment being trained, so that the run's params.json
    records the values actually used."""
    defaults = TASK_DEFAULTS[params['env_name']]
    for key in TASK_PARAMS:
        if params.get(key) is None:
            params[key] = defaults[key]
    return params
