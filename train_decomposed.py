import os
import pathlib
import sys

import click
import numpy as np
import json
from mpi4py import MPI

from baselines import logger
from baselines.common import set_global_seeds
from baselines.common.mpi_moments import mpi_moments
import baselines.her.experiment.config_decomposed as config_decomposed
from baselines.her.rollout_decomposed import DecomposedRolloutWorker
from baselines.her.util import mpi_fork, DUAL_DIST_BY_ALGO
import envs

import os.path as osp
import tempfile
import datetime
import pickle
import tensorflow as tf
import wandb

from utils import FigManager, plot_trajectories, record_video, get_option_colors, \
    count_unique_states

g_start_time = int(datetime.datetime.now().timestamp())


def mpi_average(value):
    if value == []:
        value = [0.]
    if not isinstance(value, list):
        value = [value]
    return mpi_moments(np.array(value))[0]


def sample_skill(num_skills, rollout_batch_size):
    """Draw a batch of skills from the standard normal the skill space uses."""
    return np.random.randn(rollout_batch_size, num_skills)


def _pad_to_batch(z, batch_size):
    """Pad a short skill batch with zeros so the networks get a full batch."""
    if len(z) == batch_size:
        return z
    return np.concatenate([z, np.zeros((batch_size - len(z), z.shape[1]))], axis=0)


def iod_eval(eval_dir, env_name, evaluator, video_evaluator,
             num_skills_robot, num_skills_object,
             epoch, n_random_trajectories, num_step_per_hl_z_cmd=None):
    generated_goal_object = False

    video_eval_options = dict()
    # Video eval
    for level, num_skills in zip(["robot", "object"], [num_skills_robot, num_skills_object]):
        if num_skills == 2:  # 9 directions on the 2-D plane
            video_eval_options[level] = []
            for dist in [4.5]:
                for angle in [3, 2, 1, 4]:
                    video_eval_options[level].append(
                        [dist * np.cos(angle * np.pi / 4), dist * np.sin(angle * np.pi / 4)])
            video_eval_options[level].append([0, 0])
            for dist in [4.5]:
                for angle in [0, 5, 6, 7]:
                    video_eval_options[level].append(
                        [dist * np.cos(angle * np.pi / 4), dist * np.sin(angle * np.pi / 4)])
            video_eval_options[level] = np.array(video_eval_options[level])
        elif num_skills <= 5:
            video_eval_options[level] = []
            for dist in [-4.5, -2.25, 2.25, 4.5]:
                for dim in range(num_skills):
                    cur_option = [0] * num_skills
                    cur_option[dim] = dist
                    video_eval_options[level].append(cur_option)
            video_eval_options[level].append([0.] * num_skills)
            video_eval_options[level] = np.array(video_eval_options[level])
        else:
            video_eval_options[level] = np.random.randn(9, num_skills) * 4.5 / 1.25

        video_eval_options[level] = video_eval_options[level] / 4.5 * 1.25
    # Random skill video
    video_evaluator.clear_history()
    video_evaluator.render = 'rgb_array'
    h = 0
    imgss = []
    while h < len(video_eval_options['object']):
        l = 0
        while l < len(video_eval_options['robot']):
            z_robot = video_eval_options['robot'][l:l + video_evaluator.rollout_batch_size]
            z_object = video_eval_options['object'][h:h + video_evaluator.rollout_batch_size]
            # the two skill lists need not run out together; pad both to a full
            # batch and drop the images the padding produced
            batch = video_evaluator.rollout_batch_size
            remainder = batch - min(len(z_robot), len(z_object))
            z_robot = _pad_to_batch(z_robot, batch)
            z_object = _pad_to_batch(z_object, batch)
            imgs, _ = video_evaluator.generate_rollouts(generated_goal_object=generated_goal_object,
                                                        z_robot=z_robot, z_object=z_object,
                                                        has_hl_policy=True,
                                                        num_step_per_hl_z_cmd=num_step_per_hl_z_cmd)

            for j in range(len(imgs) - remainder):
                imgss.append(imgs[j])

            l += video_evaluator.rollout_batch_size
        if num_skills_robot > 0:
            z_object = video_eval_options['object'][h:h + video_evaluator.rollout_batch_size]
            filename = f'{eval_dir}/videos/Random/epoch_{epoch}/z_object_{"_".join(f"{val:.3f}" for val in z_object.squeeze())}.mp4'
            record_video(filename, imgss)
            imgss = []

        h += video_evaluator.rollout_batch_size

    # flush the remaining images
    if imgss:
        filename = f'{eval_dir}/videos/Random/epoch_{epoch}.mp4'
        record_video(filename, imgss)

    # HL policy video
    imgss_with_hl_policy = []
    video_evaluator.clear_history()
    video_evaluator.render = 'rgb_array'
    for i in range(0, 10, video_evaluator.rollout_batch_size):
        imgs_with_hl_policy, _, z_robot, z_object = video_evaluator.generate_rollouts(generated_goal_object=False,
                                                                                  has_hl_policy=True,
                                                                                  use_hl_policy=True,
                                                                                  num_step_per_hl_z_cmd=num_step_per_hl_z_cmd)

        for j in range(len(imgs_with_hl_policy)):
            imgss_with_hl_policy.append(imgs_with_hl_policy[j])

    if imgss_with_hl_policy:
        filename_hl = f'{eval_dir}/videos/HL_policy/epoch_{epoch}.mp4'
        record_video(filename_hl, imgss_with_hl_policy)
    video_evaluator.render = False

    # Plot eval
    num_skills = num_skills_robot + num_skills_object
    random_eval_options = np.random.randn(n_random_trajectories, num_skills)
    random_eval_option_colors = get_option_colors(random_eval_options * 2)

    for cur_type in ['Random', 'HL_policy']:
        robot_xys = []
        object_xys = []
        object_rel_xys = []
        evaluator.clear_history()
        l = 0
        num_trajs = len(random_eval_options)
        cur_colors = random_eval_option_colors

        while l < num_trajs:
            z = random_eval_options[l:l + evaluator.rollout_batch_size]

            if len(z) != evaluator.rollout_batch_size:
                remainder = evaluator.rollout_batch_size - z.shape[0]
                z = np.concatenate([z, np.zeros((remainder, z.shape[1]))], axis=0)
            else:
                remainder = 0

            if 'HL' in cur_type:
                rollouts = evaluator.generate_rollouts(generated_goal_object=False,
                                                       has_hl_policy=True, use_hl_policy=True,
                                                       num_step_per_hl_z_cmd=num_step_per_hl_z_cmd)
            else:  # Random
                rollouts = evaluator.generate_rollouts(generated_goal_object=generated_goal_object,
                                                       z_robot=z[:, :num_skills_robot],
                                                       z_object=z[:, num_skills_robot:],
                                                       has_hl_policy=True)
            # rollouts[obs_key].shape: (rollout_batch_size, T, obs_dim)
            obs_key = 'o_full'
            if env_name == 'AntBox':
                # flat: obj_pos(0-2), velp(3-5), yaw sin/cos(6-7), rel(8-10)
                robot_rel_start = 8
                robot_plot_name = 'RobotTrunk'
            else:  # Ant, Humanoid
                # flat: obj_pos(0-2), velp(3-5), rel(6-8)
                robot_rel_start = 6
                robot_plot_name = 'RobotTrunk' if env_name == 'Ant' else 'RobotTorso'
            object_xy = rollouts[obs_key][:, :, [0, 1]]
            # the observation carries robot - object, so negate it for object - robot
            object_rel_xy = -rollouts[obs_key][:, :, [robot_rel_start, robot_rel_start + 1]]
            n = evaluator.rollout_batch_size - remainder
            object_xys.extend(object_xy[:n])
            robot_xys.extend((object_xy - object_rel_xy)[:n])
            object_rel_xys.extend(object_rel_xy[:n])
            l += evaluator.rollout_batch_size

        list_to_plot = [
            (f'EvalOp__TrajPlotWithCFrom{cur_type}', object_xys),
            (f'EvalOp__{robot_plot_name}PlotWithCFrom{cur_type}', robot_xys),
            (f'EvalOp__ObjectRelTo{robot_plot_name}PlotWithCFrom{cur_type}', object_rel_xys),
        ]
        for label, trajs in list_to_plot:
            with FigManager(label, epoch, eval_dir, cur_type=cur_type) as fm:
                if env_name in ('Ant', 'AntBox'):
                    scale_factor = evaluator.T / 100
                    is_robot_plot = label.endswith(f'{robot_plot_name}PlotWithCFrom{cur_type}')
                    base_limit = 4 if is_robot_plot else 2
                    plot_axis = [-base_limit * scale_factor, base_limit * scale_factor,
                                 -base_limit * scale_factor, base_limit * scale_factor]
                elif env_name == 'Humanoid':
                    plot_axis = [-4.5, 4.5, -4.5, 4.5]
                else:
                    plot_axis = None
                plot_trajectories(
                    trajs, cur_colors, plot_axis=plot_axis, ax=fm.ax
                )

            txt_file_path = os.path.join(eval_dir + '/trajs', cur_type, label + '_epoch_' + str(epoch) + '.txt')
            plot_path = pathlib.Path(txt_file_path)
            plot_path.parent.mkdir(parents=True, exist_ok=True)

            with open(txt_file_path, 'a') as f:
                f.write(f'Epoch {epoch}:\n')
                trajs = np.array(trajs)
                np.savetxt(f, trajs.reshape(trajs.shape[0], -1), fmt='%.6f')


def train(
        logdir, policy, rollout_worker, env_name,
        evaluator, video_evaluator, n_epochs, train_start_epoch, train_hl_start_epoch,
        n_test_rollouts, n_plot_rollouts, n_test_rollouts_state_coverage, n_test_runs_state_coverage,
        n_cycles, n_batches, policy_save_interval,
        hl_n_cycles, hl_n_batches,
        save_policies, num_skills_object, num_skills_robot,
        batch_size,
        sk_r_scale,
        plot_freq, n_random_trajectories,
        skill_scope,
        num_step_per_hl_z_cmd, save_weights, resume,
        **kwargs
):
    rank = MPI.COMM_WORLD.Get_rank()

    latest_weight_path = os.path.join(logger.get_dir(), 'weights', 'latest')
    best_weight_path = os.path.join(logger.get_dir(), 'weights', 'best')
    periodic_weight_path = os.path.join(logger.get_dir(), 'weights', 'epoch_{}')


    restore_info_path = os.path.join(logger.get_dir(), 'restore_info.pkl')
    with open(restore_info_path, 'wb') as f:
        pickle.dump(dict(
            dimo_robot=policy.dimo_robot,
            dimo_object=policy.dimo_object,
            dimz_robot=policy.dimz_robot,
            dimz_object=policy.dimz_object,
            dimg_object=policy.dimg_object,
            dimu=policy.dimu,
            hidden=policy.hidden,
            layers=policy.layers,
        ), f)

    start_epoch = 0
    if resume:
        start_epoch = policy.load_checkpoint(resume) + 1
        logger.info('Resuming from {} at epoch {}'.format(resume, start_epoch))

    logger.info("Training...")
    best_success_rate = -1

    for epoch in range(start_epoch, n_epochs):
        # train
        rollout_worker.clear_history()
        train_hl_policy = epoch >= train_hl_start_epoch
        _n_cycles = hl_n_cycles if train_hl_policy else n_cycles
        if epoch == train_hl_start_epoch:
            rollout_worker.convert_to_envs_with_task()
            evaluator.convert_to_envs_with_task()
            video_evaluator.convert_to_envs_with_task()

        for cycle in range(_n_cycles):
            generated_goal_object = False
            if train_hl_start_epoch <= epoch:  # train high level policy
                episode = rollout_worker.generate_rollouts(generated_goal_object=generated_goal_object,
                                                           has_hl_policy=True, use_hl_policy=True,
                                                           num_step_per_hl_z_cmd=num_step_per_hl_z_cmd)

            else:
                z_robot = sample_skill(num_skills_robot, rollout_worker.rollout_batch_size)
                z_object = sample_skill(num_skills_object, rollout_worker.rollout_batch_size)

                if train_start_epoch <= epoch:
                    episode = rollout_worker.generate_rollouts(generated_goal_object=generated_goal_object,
                                                               z_robot=z_robot,
                                                               z_object=z_object,
                                                               has_hl_policy=True)
                else:
                    episode = rollout_worker.generate_rollouts(generated_goal_object=generated_goal_object,
                                                               z_robot=z_robot,
                                                               z_object=z_object, random_action=True,
                                                               has_hl_policy=True)

            policy.store_episode(episode, use_hl_policy=True)
            if not train_hl_policy:
                policy.store_episode(episode, use_hl_policy=False)

            _n_batches = n_batches if epoch < train_hl_start_epoch else hl_n_batches
            for batch in range(_n_batches):
                if train_hl_start_epoch <= epoch:  # high level policy
                    policy.train_hl()
                elif train_start_epoch <= epoch:
                    policy.train()

                # train skill discriminator
                if sk_r_scale > 0 and epoch < train_hl_start_epoch:
                    o_robot_s = policy.buffer.buffers['o_robot'][0: policy.buffer.current_size]
                    o_object_s = policy.buffer.buffers['o_object'][0: policy.buffer.current_size]
                    o2_robot_s = policy.buffer.buffers['o_robot'][0: policy.buffer.current_size][:, 1:, :]
                    o2_object_s = policy.buffer.buffers['o_object'][0: policy.buffer.current_size][:, 1:, :]
                    z_robot_s = policy.buffer.buffers['z_robot'][0: policy.buffer.current_size]
                    z_object_s = policy.buffer.buffers['z_object'][0: policy.buffer.current_size]

                    T = z_object_s.shape[-2]
                    episode_idxs = np.random.randint(0, policy.buffer.current_size, batch_size)
                    t_samples = np.random.randint(T, size=batch_size)

                    o_robot_s_batch, o_object_s_batch = o_robot_s[episode_idxs, t_samples], o_object_s[episode_idxs, t_samples]
                    o2_robot_s_batch, o2_object_s_batch = o2_robot_s[episode_idxs, t_samples], o2_object_s[
                        episode_idxs, t_samples]
                    z_robot_s_batch, z_object_s_batch = z_robot_s[episode_idxs, t_samples], z_object_s[episode_idxs, t_samples]
                    if train_start_epoch <= epoch:
                        policy.train_sk(o_robot_s_batch, o_object_s_batch, o2_robot_s_batch,
                                        o2_object_s_batch, z_robot_s_batch, z_object_s_batch)
                    if policy.dual_dist != 'l2':
                        add_dict = dict()
                        for sc in skill_scope:
                            if sc != 'robot_disc':
                                policy.train_sk_dist(sc, o_robot_s_batch, o_object_s_batch, z_robot_s_batch,
                                                     z_object_s_batch, o2_robot_s_batch, o2_object_s_batch,
                                                     add_dict)
                    if train_start_epoch <= epoch:
                        for sc in skill_scope:
                            if sc == 'robot_disc':
                                policy.train_latent_dynamics(o_robot_s_batch, o2_robot_s_batch, o_object_s_batch,
                                                             z_robot_s_batch, z_object_s_batch)
            if train_hl_start_epoch <= epoch:  # high level policy
                policy.update_hl_target_net()
            elif train_start_epoch <= epoch:
                policy.update_target_net()

        if plot_freq != 0 and (epoch % plot_freq == 0 or epoch == train_hl_start_epoch - 1):
            iod_eval(logdir, env_name, evaluator, video_evaluator,
                     num_skills_robot, num_skills_object,
                     epoch, n_random_trajectories,
                     num_step_per_hl_z_cmd=num_step_per_hl_z_cmd)

        if env_name == 'AntBox':
            # o_full: object obs (0-7, with the box yaw), then the robot obs
            robot_coords = [8, 9, 10]
            target_coords = [0, 1, 2]
            grid_size = 0.05
        else:  # Ant, Humanoid
            # o_full: object obs (0-5), then the robot obs
            robot_coords = [6, 7, 8]
            target_coords = [0, 1, 2]
            grid_size = 0.05

        # state coverage
        if epoch == train_hl_start_epoch - 1:
            evaluator.clear_history()
            visited_obj_states_nums, visited_robot_states_nums = [], []
            assert n_test_rollouts_state_coverage % evaluator.rollout_batch_size == 0, "n_test_rollouts_state_coverage must be divisible by evaluator.rollout_batch_size."
            iter_num = n_test_rollouts_state_coverage // evaluator.rollout_batch_size
            for _ in range(n_test_runs_state_coverage):
                rollouts_concatenated = np.array([])
                for i in range(iter_num):
                    z_robot = sample_skill(num_skills_robot, evaluator.rollout_batch_size)
                    z_object = sample_skill(num_skills_object, evaluator.rollout_batch_size)

                    rollouts = evaluator.generate_rollouts(generated_goal_object=False,
                                                           z_robot=z_robot,
                                                           z_object=z_object)
                    rollouts_concatenated = rollouts['o_full'].copy() if i == 0 \
                                                else np.concatenate([rollouts_concatenated, rollouts['o_full']], axis=0)
                current_obj_visited_states_num = count_unique_states(rollouts_concatenated, target_coords[0],
                                                                     target_coords[1], grid_size=grid_size)
                current_robot_visited_states_num = count_unique_states(rollouts_concatenated, robot_coords[0],
                                                                       robot_coords[1], grid_size=grid_size)
                visited_obj_states_nums.append(current_obj_visited_states_num)
                visited_robot_states_nums.append(current_robot_visited_states_num)
            log_names = ['obj_stat_cov', 'rob_stat_cov']
            datas = [visited_obj_states_nums, visited_robot_states_nums]
            for log_name, data in zip(log_names, datas):
                logger.record_tabular('plot/' + log_name + '/mean', np.mean(data))
                logger.record_tabular('plot/' + log_name + '/std', np.std(data))

        # test
        evaluator.clear_history()
        visited_obj_states_nums, visited_robot_states_nums = [], []
        _n_test_rollouts = n_plot_rollouts if epoch == n_epochs - 1 else n_test_rollouts
        for _ in range(_n_test_rollouts):
            if train_hl_start_epoch <= epoch:
                rollouts = evaluator.generate_rollouts(generated_goal_object=False,
                                                       has_hl_policy=True, use_hl_policy=True,
                                                       num_step_per_hl_z_cmd=num_step_per_hl_z_cmd)
            else:  # Random
                z_robot = sample_skill(num_skills_robot, evaluator.rollout_batch_size)
                z_object = sample_skill(num_skills_object, evaluator.rollout_batch_size)

                rollouts = evaluator.generate_rollouts(generated_goal_object=False,
                                                       z_robot=z_robot,
                                                       z_object=z_object,
                                                       has_hl_policy=True)

            current_obj_visited_states_num = count_unique_states(rollouts['o_full'], target_coords[0], target_coords[1],
                                                                 grid_size=grid_size)
            current_robot_visited_states_num = count_unique_states(rollouts['o_full'], robot_coords[0], robot_coords[1],
                                                                   grid_size=grid_size)
            visited_obj_states_nums.append(current_obj_visited_states_num)
            visited_robot_states_nums.append(current_robot_visited_states_num)

        # record logs
        log_names = ['obj_stat_cov', 'rob_stat_cov']
        datas = [visited_obj_states_nums, visited_robot_states_nums]
        for log_name, data in zip(log_names, datas):
            logger.record_tabular('test/' + log_name + '/mean', np.mean(data))
            logger.record_tabular('test/' + log_name + '/std', np.std(data))

        logger.record_tabular('epoch', epoch)
        for key, val in evaluator.logs('test', use_high_level_policy=True):
            logger.record_tabular(key, mpi_average(val))
        for key, val in rollout_worker.logs('train', use_high_level_policy=True):
            logger.record_tabular(key, mpi_average(val))
        for key, val in policy.logs(is_policy_training=(train_start_epoch <= epoch),
                                    is_hl_policy_training=(train_hl_start_epoch <= epoch)):
            logger.record_tabular(key, mpi_average(val))

        logger.record_tabular('best_success_rate', best_success_rate)

        if rank == 0:
            logger.dump_tabular()

        success_rate = mpi_average(evaluator.current_success_rate())
        if rank == 0 and success_rate >= best_success_rate and (save_policies or save_weights):
            best_success_rate = success_rate
            logger.info(
                'New best success rate: {}. Saving weights to {} ...'.format(best_success_rate, best_weight_path))
            if save_weights:
                evaluator.save_weights(best_weight_path)
        if rank == 0 and policy_save_interval > 0 and epoch % policy_save_interval == 0 and (save_policies or save_weights):
            if save_weights:
                weight_path = periodic_weight_path.format(epoch)
                logger.info('Saving periodic weight to {} ...'.format(weight_path))
                os.makedirs(weight_path, exist_ok=True)
                evaluator.save_weights(weight_path)

        if rank == 0 and save_weights:
            policy.save_checkpoint(latest_weight_path, epoch)

        # make sure that different threads have different seeds
        local_uniform = np.random.uniform(size=(1,))
        root_uniform = local_uniform.copy()
        MPI.COMM_WORLD.Bcast(root_uniform, root=0)
        if rank != 0:
            assert local_uniform[0] != root_uniform[0]


def launch(
        run_group, env_name, n_epochs, train_start_epoch, num_cpu, seed, replay_strategy,
        policy_save_interval, clip_return, binding, logging,
        num_skills_robot, num_skills_object, version, n_cycles, plot_freq,
        n_random_trajectories,
        sk_r_scale, et_r_scale, sk_clip, et_clip,
        max_path_length, hidden, layers, rollout_batch_size, batch_size, n_batches, polyak,
        dual_init_lambda, dual_lam_opt, dual_slack,
        inner, random_eps, noise_eps, lr, sk_lam_lr, buffer_size, algo_name, robot_disc_weight,
        hl_et_r_scale, hl_lr, hl_buffer_size, hl_batch_size, train_hl_start_epoch, hl_n_cycles, hl_n_batches,
        load_weight, obj_range, goal_radius_min, goal_radius_max, goal_angle,
        distance_threshold,
        num_step_per_hl_z_cmd, save_weights, resume,
        save_policies=False,
):
    assert num_skills_object > 0
    assert num_skills_robot >= 0

    tf.compat.v1.disable_eager_execution()

    # Fork for multi-CPU MPI implementation.
    if num_cpu > 1:
        whoami = mpi_fork(num_cpu, binding)
        if whoami == 'parent':
            sys.exit(0)
        import baselines.common.tf_util as U
        U.single_threaded_session().__enter__()
    rank = MPI.COMM_WORLD.Get_rank()

    # Configure logging

    if logging:
        logdir = ''
        logdir += f'logs/{run_group}/'
        if 'SLURM_JOB_ID' in os.environ:
            logdir += f's_{os.environ["SLURM_JOB_ID"]}.'
        if 'SLURM_PROCID' in os.environ:
            logdir += f'{os.environ["SLURM_PROCID"]}.'
        if 'SLURM_RESTART_COUNT' in os.environ:
            logdir += f'rs_{os.environ["SLURM_RESTART_COUNT"]}.'
        logdir += f'{g_start_time}_HL_'  # high level policy
        logdir += str(env_name)
        logdir += '_ns' + str(num_skills_object)
        logdir += '_ns' + str(num_skills_robot)
        logdir += '_sk' + str(sk_r_scale)
        logdir += '_et' + str(et_r_scale)
        if hl_et_r_scale is None:
            logdir += '_hlet' + str(config_decomposed.DEFAULT_PARAMS['hl_et_r_scale'])
        else:
            logdir += '_hlet' + str(hl_et_r_scale)
    else:
        logdir = osp.join(tempfile.gettempdir(),
                          datetime.datetime.now().strftime("openai-%Y-%m-%d-%H-%M-%S-%f"))

    if rank == 0:
        if logdir or logger.get_dir() is None:
            logger.configure(dir=logdir)
    else:
        logger.configure()  # use temp folder for other rank
    logdir = logger.get_dir()
    assert logdir is not None
    os.makedirs(logdir, exist_ok=True)

    # Seed everything.
    rank_seed = seed + 1000000 * rank
    set_global_seeds(rank_seed)

    # Prepare params.
    params = config_decomposed.DEFAULT_PARAMS
    params['env_name'] = env_name
    params['seed'] = seed
    params['replay_strategy'] = replay_strategy
    params['binding'] = binding
    params['version'] = version
    params['n_cycles'] = n_cycles
    params['hl_n_cycles'] = hl_n_cycles if hl_n_cycles is not None else n_cycles
    params['num_cpu'] = num_cpu
    params['num_skills_robot'] = num_skills_robot
    params['num_skills_object'] = num_skills_object
    params['plot_freq'] = plot_freq
    params['n_random_trajectories'] = n_random_trajectories
    if sk_r_scale is not None:
        params['sk_r_scale'] = sk_r_scale
    if et_r_scale is not None:
        params['et_r_scale'] = et_r_scale
    if hl_et_r_scale is not None:
        params['hl_et_r_scale'] = hl_et_r_scale
    params['sk_clip'] = sk_clip
    params['et_clip'] = et_clip
    params['max_path_length'] = max_path_length
    params['hidden'] = hidden
    params['layers'] = layers
    params['rollout_batch_size'] = rollout_batch_size
    params['batch_size'] = batch_size
    params['hl_batch_size'] = hl_batch_size if hl_batch_size is not None else batch_size
    params['n_batches'] = n_batches
    params['hl_n_batches'] = hl_n_batches if hl_n_batches is not None else n_batches
    params['polyak'] = polyak
    params['dual_init_lambda'] = dual_init_lambda
    params['dual_lam_opt'] = dual_lam_opt
    params['dual_slack'] = dual_slack
    params['dual_dist'] = DUAL_DIST_BY_ALGO[algo_name]
    if robot_disc_weight is not None:
        params['robot_disc_weight'] = robot_disc_weight
    params['inner'] = inner
    params['random_eps'] = random_eps
    params['noise_eps'] = noise_eps
    params['lr'] = lr
    params['hl_lr'] = hl_lr
    params['sk_lam_lr'] = sk_lam_lr
    params['buffer_size'] = buffer_size
    params['hl_buffer_size'] = hl_buffer_size
    params['algo_name'] = algo_name
    params['max_timesteps'] = (train_hl_start_epoch * params['n_cycles'] * params['n_batches']
                               + (n_epochs - train_hl_start_epoch) * params['hl_n_cycles'] * params[
                                   'hl_n_batches']) * num_cpu
    params['train_start_epoch'] = train_start_epoch
    params['train_hl_start_epoch'] = train_hl_start_epoch
    params['obj_range'] = obj_range
    params['goal_radius_min'] = goal_radius_min
    params['goal_radius_max'] = goal_radius_max
    params['goal_angle'] = goal_angle
    params['distance_threshold'] = distance_threshold
    envs.resolve_task_params(params)

    if load_weight is not None:
        params['load_weight'] = load_weight

    if params['load_weight']:
        if type(params['load_weight']) is list:
            params['load_weight'] = params['load_weight'][seed]
        weight_path = params['load_weight']
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"Weight path '{params['load_weight']}' not found")

    else:
        weight_path = None
    with open(os.path.join(logger.get_dir(), 'params.json'), 'w') as f:
        json.dump(params, f)
    params = config_decomposed.prepare_params(params)

    exp_name = logdir.split('/')[-1]

    if 'WANDB_API_KEY' in os.environ:
        # wandb runs only once a project and an entity are filled in here
        wandb.init(project="", entity="", group=run_group, name=exp_name, config=params)

    def make_env(_max_path_length):
        return envs.make_env(params, _max_path_length, decomposed=True)

    params['make_env'] = lambda _max_path_length=max_path_length: make_env(_max_path_length)

    config_decomposed.log_params(params, logger=logger)

    dims_all = config_decomposed.configure_dims_multi(params)
    policy = config_decomposed.configure_agent_multi(dims=dims_all, params=params,
                                                                weight_path=weight_path,
                                                                clip_return=clip_return)

    render = False

    rollout_params = {
        'exploit': False,
        'use_target_net': False,
        'use_demo_states': True,
        'compute_Q': False,
        'T': params['T'],
        'render': render,
    }

    eval_params = {
        'exploit': True,
        'use_target_net': params['test_with_polyak'],
        'use_demo_states': False,
        'compute_Q': True,
        'T': params['T'],
    }

    for name in ['rollout_batch_size', 'gamma', 'noise_eps', 'random_eps']:
        rollout_params[name] = params[name]
        eval_params[name] = params[name]

    rollout_worker = DecomposedRolloutWorker(make_env, policy, dims_all, logger, **rollout_params)
    rollout_worker.seed(rank_seed)

    evaluator = DecomposedRolloutWorker(make_env, policy, dims_all, logger, **eval_params)
    evaluator.seed(rank_seed)

    video_evaluator = DecomposedRolloutWorker(make_env, policy, dims_all, logger,
                                         **dict(eval_params, rollout_batch_size=1))
    video_evaluator.seed(rank_seed)

    train(
        logdir=logdir, policy=policy, rollout_worker=rollout_worker, env_name=env_name,
        evaluator=evaluator, video_evaluator=video_evaluator,
        n_epochs=n_epochs, train_start_epoch=train_start_epoch,
        train_hl_start_epoch=train_hl_start_epoch, n_test_rollouts=params['n_test_rollouts'], n_plot_rollouts=params['n_plot_rollouts'],
        n_test_rollouts_state_coverage=params['n_test_rollouts_state_coverage'],
        n_test_runs_state_coverage=params['n_test_runs_state_coverage'],
        n_cycles=params['n_cycles'], n_batches=params['n_batches'],
        policy_save_interval=policy_save_interval,
        hl_n_cycles=params['hl_n_cycles'], hl_n_batches=params['hl_n_batches'], hl_batch_size=params['_hl_batch_size'],
        save_policies=save_policies, num_skills_object=params['num_skills_object'],
        num_skills_robot=params['num_skills_robot'],
        batch_size=params['_batch_size'], sk_r_scale=params['sk_r_scale'],
        plot_freq=params['plot_freq'],
        n_random_trajectories=params['n_random_trajectories'],
        skill_scope=params['skill_scope'],
        num_step_per_hl_z_cmd=num_step_per_hl_z_cmd, save_weights=save_weights,
        resume=resume
    )


@click.command()
@click.option('--run_group', type=str, default='EXP')
@click.option('--env_name', type=click.Choice(['Ant', 'AntBox', 'Humanoid']))
@click.option('--n_epochs', type=int, default=50, help='the number of training epochs to run')
@click.option('--train_start_epoch', type=int, default=0)
@click.option('--train_hl_start_epoch', type=int, default=100)
@click.option('--num_step_per_hl_z_cmd', type=int, default=10)
@click.option('--num_cpu', type=int, default=1, help='the number of CPU cores to use (using MPI)')
@click.option('--seed', type=int, default=0,
              help='the random seed used to seed both the environment and the training code')
@click.option('--policy_save_interval', type=int, default=1,
              help='the interval with which policy pickles are saved. If set to 0, only the best and latest policy will be pickled.')
@click.option('--n_cycles', type=int, default=50, help='n_cycles')
@click.option('--hl_n_cycles', type=int, default=None, help='hl_n_cycles')
@click.option('--replay_strategy', type=click.Choice(['future', 'final', 'none']), default='future',
              help='replay strategy to be used.')
@click.option('--clip_return', type=int, default=0, help='whether or not returns should be clipped')
@click.option('--binding', type=click.Choice(['none', 'core']), default='core',
              help='configure mpi using bind-to none or core.')
@click.option('--logging', type=bool, default=False, help='whether or not logging')
@click.option('--num_skills_object', type=int, default=5)
@click.option('--num_skills_robot', type=int, default=5)
@click.option('--version', type=int, default=0, help='version')
@click.option('--plot_freq', type=int, default=1)
@click.option('--n_random_trajectories', type=int, default=200)
@click.option('--sk_r_scale', type=float, default=None)
@click.option('--et_r_scale', type=float, default=None)
@click.option('--hl_et_r_scale', type=float, default=None)
@click.option('--sk_clip', type=int, default=1)
@click.option('--et_clip', type=int, default=1)
@click.option('--max_path_length', type=int, default=50)
@click.option('--hidden', type=int, default=256)
@click.option('--layers', type=int, default=3)
@click.option('--rollout_batch_size', type=int, default=2)
@click.option('--batch_size', type=int, default=256)
@click.option('--hl_batch_size', type=int, default=None)
@click.option('--n_batches', type=int, default=40)
@click.option('--hl_n_batches', type=int, default=None)
@click.option('--polyak', type=float, default=0.95)
@click.option('--dual_init_lambda', type=float, default=1)
@click.option('--dual_lam_opt', type=str, default='adam')
@click.option('--dual_slack', type=float, default=0.)
@click.option('--robot_disc_weight', type=float, default=None)
@click.option('--inner', type=int, default=0)
@click.option('--random_eps', type=float, default=0.3)
@click.option('--noise_eps', type=float, default=0.2)
@click.option('--lr', type=float, default=0.0001)
@click.option('--hl_lr', type=float, default=0.0005)
@click.option('--sk_lam_lr', type=float, default=0.001)
@click.option('--buffer_size', type=int, default=1000000)
@click.option('--hl_buffer_size', type=int, default=1000000)
@click.option('--algo_name', type=click.Choice(['csd', 'lsd']), required=True,
              help='skill discovery objective; picks the dual distance')
@click.option('--load_weight', type=str, default=None)
@click.option('--obj_range', type=float, default=None,
              help='radius of the circle the robot starts on (R_init)')
@click.option('--goal_radius_min', type=float, default=None)
@click.option('--goal_radius_max', type=float, default=None)
@click.option('--goal_angle', type=float, default=None,
              help='half-width of the goal angle window, in degrees')
@click.option('--distance_threshold', type=float, default=None,
              help='goal-reaching success threshold; defaults per environment')
@click.option('--resume', type=str, default=None,
              help='weights/latest directory of a run to carry on from')
@click.option('--save_weights', type=bool, default=False)  # write the --resume checkpoint every epoch
def main(**kwargs):
    launch(**kwargs)


if __name__ == '__main__':
    main()
