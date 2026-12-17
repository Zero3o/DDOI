import numpy as np
from mujoco_py import MujocoException

from baselines.her.rollout import RolloutWorker
from baselines.her.util import convert_episode_to_batch_major


class DecomposedRolloutWorker(RolloutWorker):

    def _init_buffers(self):
        self.g_object = np.empty((self.rollout_batch_size, self.dims['g_object']), np.float32)  # goals
        self.initial_o_full = np.empty((self.rollout_batch_size, self.dims['o_full']), np.float32)
        self.initial_o_robot = np.empty((self.rollout_batch_size, self.dims['o_robot']), np.float32)
        self.initial_o_object = np.empty((self.rollout_batch_size, self.dims['o_object']), np.float32)
        self.initial_ag_object = np.empty((self.rollout_batch_size, self.dims['g_object']), np.float32)  # achieved goals

    def reset_rollout(self, i, generated_goal_object):
        """Resets the `i`-th rollout environment, re-samples a new goal, and updates the
        `initial_o_*`, `initial_ag_object` and `g_object` arrays accordingly.
        """
        obs = self.envs[i].reset()
        self.initial_o_full[i] = obs['full']
        self.initial_o_robot[i] = obs['robot']
        if isinstance(obs['object'], dict):  # goal-oriented env
            self.g_object[i] = obs['object']['desired_goal']
            if isinstance(generated_goal_object, np.ndarray):
                self.g_object[i] = self.envs[i].goal['object'] = generated_goal_object[i].copy()
            self.initial_o_object[i] = obs['object']['observation']
            self.initial_ag_object[i] = obs['object']['achieved_goal']
        else:
            self.g_object[i] = np.zeros_like(self.g_object[i])
            self.initial_o_object[i] = obs['object']
            self.initial_ag_object[i] = np.zeros_like(self.initial_ag_object[i])

    def reset_all_rollouts(self, generated_goal_object=False):
        """Resets all `rollout_batch_size` rollout workers.
        """
        for i in range(self.rollout_batch_size):
            self.reset_rollout(i, generated_goal_object)

    def generate_rollouts(self, generated_goal_object=False, z_robot=False,
                          z_object=False, random_action=False, stop=False, has_hl_policy=False,
                          use_hl_policy=False, num_step_per_hl_z_cmd=None):
        """Performs `rollout_batch_size` rollouts in parallel for time horizon `T` with the current
        policy acting on it accordingly.
        """
        self.reset_all_rollouts(generated_goal_object)
        # compute observations
        o_full = np.empty((self.rollout_batch_size, self.dims['o_full']), np.float32)  # observations
        o_robot = np.empty((self.rollout_batch_size, self.dims['o_robot']), np.float32)  # observations
        o_object = np.empty((self.rollout_batch_size, self.dims['o_object']), np.float32)
        ag_object = np.empty((self.rollout_batch_size, self.dims['g_object']), np.float32)  # achieved goals
        o_full[:], o_robot[:], o_object[:] = self.initial_o_full, self.initial_o_robot, self.initial_o_object
        ag_object[:] = self.initial_ag_object

        # generate episodes
        obs_full, obs_robot, obs_object, zs_robot, zs_object = [], [], [], [], []
        goals_object, ags_object = [], []

        acts = []
        dones, valids = [], []
        if has_hl_policy:
            rewards_low, rewards_high = [], []
        else:
            rewards = []
        HW = 200
        if self.render == 'rgb_array':
            imgs = np.empty([self.rollout_batch_size, self.T, HW, HW, 3])
        elif self.render == 'human':
            imgs = np.empty([self.rollout_batch_size, self.T, 992, 1648, 3])
        info_values = [np.empty((self.T, self.rollout_batch_size, self.dims['info_' + key]), np.float32) for key in
                       self.info_keys]
        Qs = []
        if use_hl_policy:
            Qzs = []
        cur_valid = np.ones(self.rollout_batch_size)
        lengths = np.full(self.rollout_batch_size, -1)
        ever_success = np.zeros(self.rollout_batch_size)
        returns_low = np.zeros(self.rollout_batch_size)
        returns_high = np.zeros(self.rollout_batch_size)

        z = np.zeros((self.rollout_batch_size, self.dims['z_robot'] + self.dims['z_object']))
        for t in range(self.T):
            if use_hl_policy:
                if (t + 1) % num_step_per_hl_z_cmd == 1:
                    skill_output = self.policy.get_skill(
                        o_full, o_robot, o_object, self.g_object,
                        compute_Q=self.compute_Q,
                        noise_eps=self.noise_eps if not self.exploit else 0.,
                        random_eps=(self.random_eps if not self.exploit else 0.) if not random_action else 1.,
                        use_target_net=self.use_target_net,
                        exploit=self.exploit,
                    )
                    if self.compute_Q:
                        z, Qz = skill_output
                        Qzs.append(Qz)
                    else:
                        z = skill_output

                    if z.ndim == 1:
                        # The non-batched case should still have a reasonable shape.
                        z = z.reshape(1, -1)
                z_robot = z[:, :self.dims['z_robot']].copy()
                z_object = z[:, self.dims['z_robot']:].copy()
            else:
                z_robot = z_robot.copy()  # selected skills
                z_object = z_object.copy()

            policy_output = self.policy.get_actions(
                o_full, o_robot, o_object, z_robot, z_object, self.g_object,
                compute_Q=self.compute_Q,
                noise_eps=self.noise_eps if not self.exploit else 0.,
                random_eps=(self.random_eps if not self.exploit else 0.) if not random_action else 1.,
                use_target_net=self.use_target_net,
                exploit=self.exploit,
            )
            if self.compute_Q:
                u, Q = policy_output
                Qs.append(Q)
            else:
                u = policy_output

            if u.ndim == 1:
                # The non-batched case should still have a reasonable shape.
                u = u.reshape(1, -1)
            o_full_new = np.empty((self.rollout_batch_size, self.dims['o_full']))
            o_robot_new = np.empty((self.rollout_batch_size, self.dims['o_robot']))
            o_object_new = np.empty((self.rollout_batch_size, self.dims['o_object']))
            ag_object_new = np.empty((self.rollout_batch_size, self.dims['g_object']))

            success = np.zeros(self.rollout_batch_size)

            if has_hl_policy:
                cur_reward_low = np.zeros(self.rollout_batch_size)
                cur_reward_high = np.zeros(self.rollout_batch_size)
            else:
                cur_reward = np.zeros(self.rollout_batch_size)
            cur_done = np.zeros(self.rollout_batch_size)
            # compute new states and observations

            for i in range(self.rollout_batch_size):
                try:
                    curr_o_new, reward, done, info = self.envs[i].step(u[i])
                    success[i] = info['is_success']
                    if success[i] > 0:
                        ever_success[i] = 1

                    if has_hl_policy:
                        cur_reward_low[i], cur_reward_high[i] = reward['low'], reward['high']
                    else:
                        cur_reward[i] = reward['low']
                    cur_done[i] = done

                    if (cur_done[i] or t == self.T - 1) and lengths[i] == -1:
                        lengths[i] = t + 1

                    if cur_valid[i]:
                        returns_low[i] += reward['low']  # for log
                        returns_high[i] += reward['high']

                    o_full_new[i] = curr_o_new['full']
                    if isinstance(curr_o_new['object'], dict):
                        o_object_new[i] = curr_o_new['object']['observation']
                        ag_object_new[i] = curr_o_new['object']['achieved_goal']
                        for idx, key in enumerate(self.info_keys):
                            info_values[idx][t, i] = info[key]
                    else:
                        o_object_new[i] = curr_o_new['object']
                        ag_object_new[i] = np.zeros_like(ag_object_new[i])

                    o_robot_new[i] = curr_o_new['robot']

                    if self.render:
                        if self.render == 'rgb_array':
                            imgs[i][t] = self.envs[i].render(mode='rgb_array', width=HW, height=HW)
                        elif self.render == 'human':
                            imgs[i][t] = self.envs[i].render()

                except MujocoException as e:
                    print("MujocoException in DecomposedRolloutWorker generated_rollouts")
                    assert stop is False
                    self.reset_all_rollouts()
                    return self.generate_rollouts(generated_goal_object=generated_goal_object,
                                                  z_robot=z_robot, z_object=z_object,
                                                  stop=True)

            if np.isnan(o_full_new).any() or np.isnan(o_robot_new).any() or np.isnan(o_object_new).any():
                self.logger.warning('NaN caught during rollout generation. Trying again...')
                self.reset_all_rollouts()
                return self.generate_rollouts()

            obs_full.append(o_full.copy())
            obs_robot.append(o_robot.copy())
            obs_object.append(o_object.copy())
            zs_robot.append(z_robot.copy())
            zs_object.append(z_object.copy())
            ags_object.append(ag_object.copy())
            goals_object.append(self.g_object.copy())
            if has_hl_policy:
                rewards_low.append(cur_reward_low.copy())
                rewards_high.append(cur_reward_high.copy())
            else:
                rewards.append(cur_reward.copy())

            dones.append(cur_done.copy())
            valids.append(cur_valid.copy())
            acts.append(u.copy())

            o_full[...] = o_full_new
            o_robot[...], o_object[...] = o_robot_new, o_object_new
            ag_object[...] = ag_object_new

            for i in range(len(cur_valid)):
                if cur_done[i]:
                    cur_valid[i] = 0

        obs_full.append(o_full.copy())
        obs_robot.append(o_robot.copy())
        obs_object.append(o_object.copy())
        ags_object.append(ag_object.copy())
        goals_object.append(self.g_object.copy())
        self.initial_o_full[:] = o_full
        self.initial_o_robot[:], self.initial_o_object[:] = o_robot, o_object

        episode = dict(
            o_full=obs_full,
            o_robot=obs_robot, o_object=obs_object,
            z_robot=zs_robot, z_object=zs_object,
            g_object=goals_object, ag_object=ags_object,
            u=acts,

            myd=dones,
            myv=valids,
        )
        if has_hl_policy:
            episode['myr_low'] = rewards_low
            episode['myr_high'] = rewards_high
        else:
            episode['myr'] = rewards
        for key, value in zip(self.info_keys, info_values):
            episode['info_{}'.format(key)] = value

        # stats
        assert ever_success.shape == (self.rollout_batch_size,)
        self.success_history.append(np.mean(ever_success))

        self.return_history_low.append(np.mean(returns_low))
        self.return_history_high.append(np.mean(returns_high))
        self.episode_length_history.append(np.mean(lengths))
        if self.compute_Q:
            self.Q_history.append(np.mean(Qs))
            if use_hl_policy:
                self.Qz_history.append(np.mean(Qzs))
        self.n_episodes += self.rollout_batch_size

        if self.render == 'rgb_array' or self.render == 'human':
            if use_hl_policy:
                return imgs, convert_episode_to_batch_major(episode), z_robot.copy(), z_object.copy()
            else:
                return imgs, convert_episode_to_batch_major(episode)

        return convert_episode_to_batch_major(episode)

