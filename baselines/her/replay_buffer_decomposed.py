import numpy as np

from baselines.her.replay_buffer import ReplayBuffer


class DecomposedReplayBuffer(ReplayBuffer):
    """
        Replay buffer for the decomposed agent.
    """

    def sample(self, agent, ir, batch_size, sk_r_scale, use_hl_policy=False, has_hl_policy=False):
        """Returns a dict {key: array(batch_size x shapes[key])}
        """
        buffers = {}

        with self.lock:
            assert self.current_size > 0
            for key in self.buffers.keys():
                buffers[key] = self.buffers[key][:self.current_size]

        buffers['o_full_2'] = buffers['o_full'][:, 1:, :]
        buffers['o_robot_2'] = buffers['o_robot'][:, 1:, :]
        buffers['o_object_2'] = buffers['o_object'][:, 1:, :]
        buffers['ag_object_2'] = buffers['ag_object'][:, 1:, :]

        transitions = self.sample_transitions(agent, ir, buffers, batch_size, sk_r_scale, use_hl_policy=use_hl_policy, has_hl_policy=has_hl_policy)

        key_check_list = ['o_full_2', 'o_robot_2', 'o_object_2', 'ag_object_2'] + list(self.buffers.keys())
        if has_hl_policy:
            key_check_list.append('r_low')
            key_check_list.append('r_high')
            if use_hl_policy:
                key_check_list.append('g_object_2')
        else:
            key_check_list.append('r')
        for key in key_check_list:
            if key != 's':
                assert key in transitions, "key %s missing from transitions" % key

        return transitions

    def store_episode(self, episode_batch):
        """episode_batch: array(batch_size x (T or T+1) x dim_key)
        """
        batch_sizes = [len(episode_batch[key]) for key in episode_batch.keys()]
        assert np.all(np.array(batch_sizes) == batch_sizes[0])
        batch_size = batch_sizes[0]

        with self.lock:
            idxs = self._get_storage_idx(batch_size)
            # load inputs into buffers
            for key in self.buffers.keys():
                if episode_batch[key].shape[-1] == 0:
                    continue  # dims_to_shapes drops a zero width, so the buffer has one axis fewer
                self.buffers[key][idxs] = episode_batch[key]

            self.n_transitions_stored += batch_size * self.T
