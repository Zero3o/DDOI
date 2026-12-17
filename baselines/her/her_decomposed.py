import numpy as np

def make_sample_her_transitions(replay_strategy, replay_k, use_hl_policy=False, has_hl_policy=False):

    if (replay_strategy == 'future') or (replay_strategy == 'final'):
        future_p = 1 - (1. / (1 + replay_k))
    else:
        future_p = 0

    def _sample_her_transitions(agent, ir, episode_batch, batch_size_in_transitions, sk_r_scale, use_hl_policy=use_hl_policy, has_hl_policy=has_hl_policy):
        """episode_batch is {key: array(buffer_size x T x dim_key)}
        """
        T = episode_batch['u'].shape[1]
        rollout_batch_size = episode_batch['u'].shape[0]
        batch_size = batch_size_in_transitions

        # Select which episodes and time steps to use.
        episode_idxs = np.random.randint(0, rollout_batch_size, batch_size)
        t_samples = []
        for i in range(batch_size):
            max_t = episode_batch['myv'][episode_idxs[i]].sum().astype(int)
            t_sample = np.random.randint(max_t)
            t_samples.append(t_sample)
        t_samples = np.array(t_samples)

        # calculate intrinsic rewards
        sk_trans = np.zeros([episode_idxs.shape[0], 1])

        if ir:
            o_robot = episode_batch['o_robot'][episode_idxs, t_samples].copy()
            o_object = episode_batch['o_object'][episode_idxs, t_samples].copy()
            o2_robot = episode_batch['o_robot_2'][episode_idxs, t_samples].copy()
            o2_object = episode_batch['o_object_2'][episode_idxs, t_samples].copy()
            z_robot = episode_batch['z_robot'][episode_idxs, t_samples].copy()
            z_object = episode_batch['z_object'][episode_idxs, t_samples].copy()
            if sk_r_scale > 0:
                sk_r = agent.run_sk(o_robot=o_robot, o_object=o_object,
                                   z_robot=z_robot, z_object=z_object, o2_robot=o2_robot, o2_object=o2_object)
                sk_trans = sk_r.copy()

        transitions = {}
        for key in episode_batch.keys():
            if key != 's':
                transitions[key] = episode_batch[key][episode_idxs, t_samples].copy()
            else:
                transitions[key] = episode_batch[key][episode_idxs].copy()
        transitions['s'] = transitions['s'].flatten().copy()

        her_indexes = np.where(np.random.uniform(size=batch_size) < future_p)
        future_offset = np.random.uniform(size=batch_size) * (T - t_samples)
        future_offset = future_offset.astype(int)
        future_t = (t_samples + 1 + future_offset)[her_indexes]

        if replay_strategy == 'final':
            future_t[:] = T

        future_ag = episode_batch['ag_object'][episode_idxs[her_indexes], future_t]
        transitions['g_object'][her_indexes] = future_ag

        if has_hl_policy:
            transitions['r_low'] = transitions['myr_low']
            transitions['r_high'] = transitions['myr_high']
        else:
            transitions['r'] = transitions['myr']

        transitions = {k: transitions[k].reshape(batch_size, *transitions[k].shape[1:])
                       for k in transitions.keys()}

        if ir:
            transitions['s'] = sk_trans.flatten().copy()

        transitions['s_w'] = 1.0
        transitions['r_w'] = 1.0
        transitions['e_w'] = 1.0

        assert(transitions['u'].shape[0] == batch_size_in_transitions)

        return transitions

    return _sample_her_transitions
