from copy import deepcopy
import numpy as np
import json
import os
import gym

from baselines import logger
from baselines.her.agent import HierarchicalAgent
from baselines.her.her import make_sample_her_transitions
import envs


DEFAULT_PARAMS = {
    # env
    'max_u': 1.,  # max absolute value of actions on different coordinates
    # agent
    'layers': 2,  # number of layers in the critic/actor networks
    'hidden': 256,  # number of neurons in each hidden layers
    'network_class_actor_critic_high_policy': 'baselines.her.actor_critic:HighActorCritic',
    'network_class_actor_critic': 'baselines.her.actor_critic:ActorCritic',
    'network_class_discriminator': 'baselines.her.discriminator:Discriminator',
    'hl_Q_lr': 0.001,  # high level critic learning rate
    'hl_pi_lr': 0.001,  # high level actor learning rate
    'Q_lr': 0.001,
    'pi_lr': 0.001,  # actor learning rate
    'sk_lr': 0.001,  # skill discriminator learning rate
    'buffer_size': int(1E6), 
    'polyak': 0.95,  # polyak averaging coefficient
    'action_l2': 1.0,  # quadratic penalty on actions (before rescaling by max_u)
    'clip_obs': 200.,
    'scope': 'agent',
    # training (high level)
    'hl_n_cycles': 50,  # per epoch
    'hl_n_batches': 10,  # training batches per cycle
    # training
    'n_cycles': 50,  # per epoch
    'rollout_batch_size': 2,  # per mpi thread
    'n_batches': 10,  # training batches per cycle
    'batch_size': 256,
    'n_test_rollouts': 10,  # number of test rollouts per epoch, each consists of rollout_batch_size rollouts
    'n_plot_rollouts': 200,
    'n_test_rollouts_state_coverage': 200,
    'n_test_runs_state_coverage': 20,
    'test_with_polyak': False,  # run test episodes with the target network
    # exploration
    'random_eps': 0.3,  # percentage of time a random action is taken
    'noise_eps': 0.2,  # std of gaussian noise added to not-completely-random actions as a percentage of max_u
    # normalization
    'norm_eps': 0.01,  # epsilon used for observation normalization
    'norm_clip': 5,  # normalized observations are cropped to this values
    # HER
    'replay_strategy': 'future',


    'num_objective': 4, # number of rl objectives

    'replay_k': 0,

    'r_scale': 10.,  # omega_stab
    'hl_r_scale': 1.0,  # high level reward scale coeff.
    'sk_r_scale': 0,
    'et_r_scale': 0.02,
    'hl_et_r_scale': 0.02,  # high level policy


    'num_skills': 1, # number of skills to learn


    'load_weight': None
}


CACHED_ENVS = {}
def cached_make_env(make_env):
    """
    Only creates a new environment from the provided function if one has not yet already been
    created. This is useful here because we need to infer certain properties of the env, e.g.
    its observation and action spaces, without any intend of actually using it.
    """
    if make_env not in CACHED_ENVS:
        env = make_env()
        CACHED_ENVS[make_env] = env
    return CACHED_ENVS[make_env]

def prepare_params(kwargs):
    # agent params
    agent_params = dict()

    def make_env():
        return envs.make_env(kwargs, kwargs['max_path_length'])
    kwargs['make_env'] = make_env
    tmp_env = cached_make_env(kwargs['make_env'])
    assert hasattr(tmp_env, '_max_episode_steps')
    kwargs['T'] = tmp_env._max_episode_steps
    tmp_env.reset()
    kwargs['max_u'] = np.array(kwargs['max_u']) if type(kwargs['max_u']) == list else kwargs['max_u']
    kwargs['gamma'] = 0.98  # fixed, instead of 1. - 1. / kwargs['T']
    if 'lr' in kwargs:
        kwargs['pi_lr'] = kwargs['lr']
        kwargs['Q_lr'] = kwargs['lr']
        kwargs['sk_lr'] = kwargs['lr']
        del kwargs['lr']
    if 'hl_lr' in kwargs:
        kwargs['hl_pi_lr'] = kwargs['hl_lr']
        kwargs['hl_Q_lr'] = kwargs['hl_lr']
        del kwargs['hl_lr']
    for name in ['buffer_size', 'hidden', 'layers',
                 'network_class_actor_critic', 'network_class_discriminator',
                 'network_class_actor_critic_high_policy', # high level policy
                 'polyak',
                 'batch_size', 'Q_lr', 'pi_lr', 'sk_lr',
                 'hl_Q_lr', 'hl_pi_lr', 'hl_buffer_size', 'hl_batch_size', # high level policy
                 'norm_eps', 'norm_clip', 'max_u',
                 'action_l2', 'clip_obs', 'scope']:
        agent_params[name] = kwargs[name]
        kwargs['_' + name] = kwargs[name]
        del kwargs[name]
    kwargs['agent_params'] = agent_params

    return kwargs

def log_params(params, logger=logger):
    for key in sorted(params.keys()):
        logger.info('{}: {}'.format(key, params[key]))

def configure_her(params):
    env = cached_make_env(params['make_env'])
    env.reset()

    her_params = {}
    for name in ['replay_strategy', 'replay_k']:
        her_params[name] = params[name]
        params['_' + name] = her_params[name]
        del params[name]

    sample_her_transitions = make_sample_her_transitions(use_hl_policy=True, **her_params)

    return sample_her_transitions

def configure_agent(dims, params, pretrain_weights, reuse=False, use_mpi=True, clip_return=True):
    sample_her_transitions = configure_her(params)
    # Extract relevant parameters.
    gamma = params['gamma']
    rollout_batch_size = params['rollout_batch_size']
    agent_params = params['agent_params']
    env_name = params['env_name']
    max_timesteps = params['max_timesteps']
    num_objective = params['num_objective']

    input_dims = dims.copy()

    # agent
    env = cached_make_env(params['make_env'])
    env.reset()
    agent_params.update({'input_dims': input_dims,  # agent takes an input observations
                        'T': params['T'],
                        'clip_pos_returns': True,  # clip positive returns
                        'clip_return': (1. / (1. - gamma))*num_objective if clip_return else np.inf,  # max abs of return
                        'rollout_batch_size': rollout_batch_size,
                        'sample_transitions': sample_her_transitions,
                        'gamma': gamma,
                        'env_name': env_name,
                        'max_timesteps': max_timesteps,
                        'r_scale': params['r_scale'],
                        'hl_r_scale': params['hl_r_scale'],
                        'sk_r_scale': params['sk_r_scale'],
                        'et_r_scale': params['et_r_scale'],
                        'hl_et_r_scale': params['hl_et_r_scale'],  # high level policy
                        'pretrain_weights': pretrain_weights,
                        'sk_clip': params['sk_clip'],
                        'et_clip': params['et_clip'],
                        'dual_init_lambda': params['dual_init_lambda'],
                        'dual_lam_opt': params['dual_lam_opt'],
                        'dual_slack': params['dual_slack'],
                        'dual_dist': params['dual_dist'],
                        'inner': params['inner'],
                        'random_eps': params['random_eps'],
                        'noise_eps': params['noise_eps'],
                        'sk_lam_lr': params['sk_lam_lr'],
                        'algo_name': params['algo_name'],
                        'train_start_epoch': params['train_start_epoch'],
                        })
    agent_params['info'] = {
        'env_name': params['env_name'],
    }
    policy = HierarchicalAgent(reuse=reuse, **agent_params, use_mpi=use_mpi)
    return policy

def configure_dims(params):
    env = cached_make_env(params['make_env'])
    env.reset()
    obs, _, _, info = env.step(env.action_space.sample())

    if isinstance(obs, dict):
        dims = {
            'o': obs['observation'].shape[0],
            'z': params['num_skills'],
            'u': env.action_space.shape[0],
            'g': obs['desired_goal'].shape[0],
        }
        for key, value in info.items():
            if 'TimeLimit' in key:
                continue
            value = np.array(value)
            if value.ndim == 0:
                value = value.reshape(1)
            dims['info_{}'.format(key)] = value.shape[0]
    else:
        dims = {
            'o': obs.shape[0],
            'z': params['num_skills'],
            'u': env.action_space.shape[0],
            'g': 3,
        }
    return dims
