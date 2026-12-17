from collections import OrderedDict, defaultdict
import os
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.data_flow_ops import StagingArea
from baselines import logger
from baselines.her.util import (
    import_function, store_args, flatten_grads, transitions_in_episode_batch, dims_to_shapes,
    load_weight)
from baselines.her.normalizer import Normalizer
from baselines.her.replay_buffer import ReplayBuffer
from baselines.common.mpi_adam import MpiAdam
from baselines.common.mpi_sgd import MpiSgd
import json
from collections import deque

tf.compat.v1.disable_eager_execution()

class HierarchicalAgent(object):
    @store_args
    def __init__(
            self, input_dims, buffer_size, hidden, layers, network_class_actor_critic, network_class_discriminator,
            polyak, batch_size, Q_lr, pi_lr, sk_lr, r_scale, sk_r_scale, et_r_scale, norm_eps,
            norm_clip, max_u, action_l2, clip_obs, scope, T, rollout_batch_size,
            clip_pos_returns, clip_return, sample_transitions, gamma, env_name, max_timesteps, pretrain_weights,
            reuse=False, history_len=10000,
            sk_clip=1, et_clip=1, obj_prior=0,
            dual_init_lambda=1., dual_lam_opt='adam', dual_slack=0., dual_dist='l2',
            inner=0, sk_lam_lr=0.001,
            **kwargs
    ):
        if self.clip_return is None:
            self.clip_return = np.inf

        self.create_actor_critic_high_policy = import_function(
            self.network_class_actor_critic_high_policy)  # high level policy
        self.create_actor_critic = import_function(self.network_class_actor_critic)
        self.create_discriminator = import_function(self.network_class_discriminator)

        self.input_shapes = dims_to_shapes(self.input_dims)
        self._init_dims()
        self.dimu = self.input_dims['u']
        self.sk_clip = sk_clip
        self.et_clip = et_clip
        self.obj_prior = obj_prior
        self.dual_init_lambda = dual_init_lambda
        self.dual_lam_opt = dual_lam_opt
        self.dual_slack = dual_slack
        self.dual_dist = dual_dist
        self.inner = inner
        self.sk_lam_lr = sk_lam_lr

        self.env_name = env_name

        # Prepare staging area for feeding data to the model.
        stage_shapes = OrderedDict()
        for key in sorted(self.input_dims.keys()):
            if key.startswith('info_'):
                continue
            stage_shapes[key] = (None, *self.input_shapes[key])
        for key in self._next_state_keys():
            stage_shapes[key + '_2'] = stage_shapes[key]
        stage_shapes['r_low'] = (None,)
        stage_shapes['r_high'] = (None,)
        stage_shapes['w_low'] = (None,)
        stage_shapes['w_high'] = (None,)
        stage_shapes['s'] = (None,)
        stage_shapes['s_w'] = ()
        stage_shapes['r_w'] = ()
        stage_shapes['e_w'] = ()

        stage_shapes['myd'] = (None,)
        self.stage_shapes = stage_shapes

        # Create network.
        with tf.compat.v1.variable_scope(self.scope):
            self.staging_tf = StagingArea(
                dtypes=[tf.float32 for _ in self.stage_shapes.keys()],
                shapes=list(self.stage_shapes.values()))
            self.buffer_ph_tf = [
                tf.compat.v1.placeholder(tf.float32, shape=shape) for shape in self.stage_shapes.values()]
            self.stage_op = self.staging_tf.put(self.buffer_ph_tf)

            self.hl_staging_tf = StagingArea(
                dtypes=[tf.float32 for _ in self.stage_shapes.keys()],
                shapes=list(self.stage_shapes.values()))
            self.hl_buffer_ph_tf = [
                tf.compat.v1.placeholder(tf.float32, shape=shape) for shape in
                self.stage_shapes.values()]
            self.hl_stage_op = self.hl_staging_tf.put(self.hl_buffer_ph_tf)

            self._build_networks(reuse)

        self._create_buffers()

        self.gl_r_low_history = deque(maxlen=history_len)
        self.gl_r_high_history = deque(maxlen=history_len)
        self.sk_r_history = deque(maxlen=history_len)
        self.et_r_history = deque(maxlen=history_len)
        self.hl_et_r_history = deque(maxlen=history_len)
        self.logp_current = 0
        self.hl_logp_current = 0
        self.et_r_scale_current = 0

        self.info_history = defaultdict(lambda: deque(maxlen=history_len))

    def _init_dims(self):
        self.dimo = self.input_dims['o']
        self.dimz = self.input_dims['z']
        self.dimg = self.input_dims['g']

    def _next_state_keys(self):
        """Keys that also get a '_2' entry holding the next state."""
        return ['o', 'g']

    def _build_networks(self, reuse):
        self._create_network(self.pretrain_weights, reuse=reuse)

    def _create_buffers(self):
        buffer_shapes = {key: (self.T if key != 'o' else self.T+1, *self.input_shapes[key])
                         for key, val in self.input_shapes.items()}
        buffer_shapes['g'] = (buffer_shapes['g'][0], self.dimg)
        buffer_shapes['ag'] = (self.T+1, self.dimg)
        buffer_shapes['myr_low'] = (self.T,)
        buffer_shapes['myr_high'] = (self.T,)
        buffer_shapes['myd'] = (self.T,)
        buffer_shapes['myv'] = (self.T,)
        buffer_size = (self.buffer_size // self.rollout_batch_size) * self.rollout_batch_size
        hl_buffer_size = (self.hl_buffer_size // self.rollout_batch_size) * self.rollout_batch_size

        self.buffer = ReplayBuffer(buffer_shapes, buffer_size, self.T, self.sample_transitions)
        self.hl_buffer = ReplayBuffer(buffer_shapes, hl_buffer_size, self.T, self.sample_transitions)

    def _random_action(self, n):
        return np.random.uniform(low=-self.max_u, high=self.max_u, size=(n, self.dimu))

    def _random_skill(self, n):  # assume continuous
        return np.random.randn(n, self.dimz)

    def _preprocess_og(self, o, g):
        o = np.clip(o, -self.clip_obs, self.clip_obs)
        g = np.clip(g, -self.clip_obs, self.clip_obs)
        return o, g

    def get_actions(self, o, z, g, noise_eps=0., random_eps=0., use_target_net=False, compute_Q=False, exploit=False):
        o, g = self._preprocess_og(o, g)
        policy = self.target if use_target_net else self.main
        vals = [policy.mu_tf]

        if compute_Q:
            vals += [policy.Q_pi_tf]

        feed = {
            policy.o_tf: o.reshape(-1, self.dimo),
            policy.z_tf: z.reshape(-1, self.dimz),
            policy.u_tf: np.zeros((o.size // self.dimo, self.dimu), dtype=np.float32)
        }

        ret = self.sess.run(vals, feed_dict=feed)

        # action postprocessing
        u = ret[0]
        noise = noise_eps * self.max_u * np.random.randn(*u.shape)  # gaussian noise
        u += noise
        u = np.clip(u, -self.max_u, self.max_u)
        u += np.random.binomial(1, random_eps, u.shape[0]).reshape(-1, 1) * (self._random_action(u.shape[0]) - u)  # eps-greedy
        if u.shape[0] == 1:
            u = u[0]
        u = u.copy()
        ret[0] = u

        if len(ret) == 1:
            return ret[0]
        else:
            return ret

    def get_skill(self, o, g, noise_eps=0.,
                  random_eps=0., use_target_net=False, compute_Q=False, exploit=False):
        o, g = self._preprocess_og(o, g)
        high_level_policy = self.hl_target if use_target_net else self.hl_main
        vals = [high_level_policy.mu_tf]

        if compute_Q:
            vals += [high_level_policy.Q_pi_tf]
        feed = {
            high_level_policy.o_tf: o.reshape(-1, self.dimo),
            high_level_policy.g_tf: g.reshape(-1, self.dimg)
        }

        ret = self.sess.run(vals, feed_dict=feed)
        u = ret[0]
        u += np.random.binomial(1, random_eps, u.shape[0]).reshape(-1, 1) * (
                self._random_skill(u.shape[0]) - u)  # eps-greedy
        if u.shape[0] == 1:
            u = u[0]
        u = u.copy()
        ret[0] = u

        if len(ret) == 1:
            return ret[0]
        else:
            return ret

    def store_episode(self, episode_batch, update_stats=True, use_hl_policy=False):
        """
        episode_batch: array of batch_size x (T or T+1) x dim_key
                       'o' and 'ag' are of size T+1, the others of size T
        """
        
        episode_batch['s'] = np.empty([episode_batch['o'].shape[0], 1])
        if use_hl_policy:
            self.hl_buffer.store_episode(episode_batch)
        else:
            self.buffer.store_episode(episode_batch)

        if update_stats:
            # add transitions to normalizer
            episode_batch['o_2'] = episode_batch['o'][:, 1:, :]
            episode_batch['ag_2'] = episode_batch['ag'][:, 1:, :]
            num_normalizing_transitions = transitions_in_episode_batch(episode_batch)

            transitions = self.sample_transitions(self, False, episode_batch, num_normalizing_transitions, 0)

            o, o_2, g = transitions['o'], transitions['o_2'], transitions['g']
            transitions['o'], transitions['g'] = self._preprocess_og(o, g)

            self.o_stats.update(transitions['o'])
            self.g_stats.update(transitions['g'])

            self.o_stats.recompute_stats()
            self.g_stats.recompute_stats()

    def get_current_buffer_size(self):
        return self.buffer.get_current_size()

    def get_current_hl_buffer_size(self):
        return self.hl_buffer.get_current_size()

    def _sync_optimizers(self):
        self.Q_adam.sync()
        self.pi_adam.sync()
        self.hl_Q_adam.sync()
        self.hl_pi_adam.sync()
        self.sk_adam.sync()
        self.sk_dual_opt.sync()
        if self.dual_dist != 'l2':
            self.sk_dist_adam.sync()

    def _grads_sk(self, o_s_batch, z_s_batch, o2_s_batch):
        run_list = [self.main_ir.sk_tf, self.sk_grad_tf]
        run_list.extend([self.main_ir.sk_lambda_tf, self.sk_dual_grad_tf])
        result = self.sess.run(run_list, feed_dict={
            self.main_ir.o_tf: o_s_batch, self.main_ir.z_tf: z_s_batch, self.main_ir.o2_tf: o2_s_batch,
        })

        return result

    def _grads_sk_dist(self, o_s_batch, z_s_batch, o2_s_batch, add_dict):
        feed_dict = {self.main_ir.o_tf: o_s_batch, self.main_ir.z_tf: z_s_batch, self.main_ir.o2_tf: o2_s_batch}

        if self.dual_dist == 's2_from_s':
            sk_dist, sk_dist_grad, sk_cst_dist = self.sess.run([self.main_ir.sk_dist_tf, self.sk_dist_grad_tf, self.main_ir.cst_dist], feed_dict=feed_dict)
        self.info_history['sk_cst_dist'].extend(sk_cst_dist)
        self.info_history['sk_dist'].extend(sk_dist)

        return sk_dist, sk_dist_grad

    def _grads(self):
        critic_loss, actor_loss, Q_grad, pi_grad, neg_logp_pi, e_w, log_et_r_scale = self.sess.run([
            self.Q_loss_tf,
            self.pi_loss_tf,
            self.Q_grad_tf,
            self.pi_grad_tf,
            self.main.neg_logp_pi_tf,
            self.e_w_tf,
            self.log_et_r_scale_tf,
        ])
        return critic_loss, actor_loss, Q_grad, pi_grad, neg_logp_pi, e_w, log_et_r_scale

    def _grads_hl(self):
        hl_critic_loss, hl_actor_loss, hl_Q_grad, hl_pi_grad, hl_neg_logp_pi, e_w, hl_log_et_r_scale = self.sess.run([
            self.hl_Q_loss_tf,
            self.hl_pi_loss_tf,
            self.hl_Q_grad_tf, self.hl_pi_grad_tf,
            self.hl_main.neg_logp_pi_tf,
            self.hl_e_w_tf,
            self.hl_log_et_r_scale_tf,
        ])

        return hl_critic_loss, hl_actor_loss, hl_Q_grad, hl_pi_grad, hl_neg_logp_pi, e_w, hl_log_et_r_scale

    def _update(self, Q_grad, pi_grad):
        self.Q_adam.update(Q_grad, self.Q_lr)
        self.pi_adam.update(pi_grad, self.pi_lr)

    def _update_hl(self, Q_grad, pi_grad):
        self.hl_Q_adam.update(Q_grad, self.hl_Q_lr)
        self.hl_pi_adam.update(pi_grad, self.hl_pi_lr)

    def sample_batch(self, ir, use_hl_buffer=False):

        buffer_to_sample = self.hl_buffer if use_hl_buffer else self.buffer
        batch_size_to_sample = self.hl_batch_size if use_hl_buffer else self.batch_size
        transitions = buffer_to_sample.sample(self, ir, batch_size_to_sample, self.sk_r_scale, use_hl_policy=True)
        weights_low = np.ones_like(transitions['r_low']).copy()
        weights_high = np.ones_like(transitions['r_high']).copy()
        if ir:
            if self.sk_clip:
                self.sk_r_history.extend(((np.clip(self.sk_r_scale * transitions['s'], *(-1, 0)))*1.00).tolist())
            else:
                self.sk_r_history.extend(((self.sk_r_scale * transitions['s']) * 1.00).tolist())
            self.gl_r_low_history.extend(self.r_scale * transitions['r_low'])
            self.gl_r_high_history.extend(self.r_scale * transitions['r_high'])

        o, o_2, g = transitions['o'], transitions['o_2'], transitions['g']
        transitions['o'], transitions['g'] = self._preprocess_og(o, g)
        transitions['o_2'], transitions['g_2'] = self._preprocess_og(o_2, g)

        transitions['w_low'] = weights_low.flatten().copy()
        transitions['w_high'] = weights_high.flatten().copy()
        transitions_batch = [transitions[key] for key in self.stage_shapes.keys()]

        return transitions_batch

    def stage_batch(self, ir, batch=None, use_hl_buffer=True):
        if batch is None:
            batch = self.sample_batch(ir, use_hl_buffer=use_hl_buffer)
        _buffer_ph_tf = self.hl_buffer_ph_tf if use_hl_buffer else self.buffer_ph_tf
        _stage_op = self.hl_stage_op if use_hl_buffer else self.stage_op

        assert len(_buffer_ph_tf) == len(batch)
        self.sess.run(_stage_op, feed_dict=dict(zip(_buffer_ph_tf, batch)))

    def run_sk(self, o, z, o2=None):
        feed_dict = {self.main_ir.o_tf: o, self.main_ir.z_tf: z, self.main_ir.o2_tf: o2}
        sk_r, cst_twoside, cst_oneside = self.sess.run([self.main_ir.sk_r_tf, self.main_ir.cst_twoside, self.main_ir.cst_oneside], feed_dict=feed_dict)
        self.info_history['cst_twoside'].extend(cst_twoside)
        self.info_history['cst_oneside'].extend(cst_oneside)
        return sk_r

    def train_sk(self, o_s_batch, z_s_batch, o2_s_batch, stage=True):
        result = self._grads_sk(o_s_batch, z_s_batch, o2_s_batch)
        sk, sk_grad, sk_lambda, sk_dual_grad = result
        self.sk_dual_opt.update(sk_dual_grad, self.sk_lam_lr)
        self.sk_adam.update(sk_grad, self.sk_lr)
        return -sk.mean()

    def train_sk_dist(self, o_s_batch, z_s_batch, o2_s_batch, add_dict, stage=True):
        sk_dist, sk_dist_grad = self._grads_sk_dist(o_s_batch, z_s_batch, o2_s_batch, add_dict)
        self.sk_dist_adam.update(sk_dist_grad, self.sk_lr)
        return -sk_dist.mean()

    def train(self, stage=True):
        if not self.buffer.current_size==0:
            if stage:
                self.stage_batch(ir=True, use_hl_buffer=False)
            critic_loss, actor_loss, Q_grad, pi_grad, neg_logp_pi, e_w, log_et_r_scale = self._grads()
            self.info_history['critic_loss'].extend([critic_loss] * neg_logp_pi.shape[0])
            self.info_history['actor_loss'].extend([actor_loss] * neg_logp_pi.shape[0])
            self._update(Q_grad, pi_grad)
            et_r_scale = np.exp(log_et_r_scale)
            if self.et_clip:
                self.et_r_history.extend((( np.clip((et_r_scale * neg_logp_pi), *(-1, 0))) * e_w ).tolist())
            else:
                self.et_r_history.extend((( et_r_scale * neg_logp_pi) * e_w ).tolist())
            self.et_r_scale_current = et_r_scale
            self.logp_current = -neg_logp_pi.mean()
            return critic_loss, actor_loss

    def train_hl(self, stage=True):
        if not self.hl_buffer.current_size == 0:
            if stage:
                self.stage_batch(ir=True, use_hl_buffer=True)
            hl_critic_loss, hl_actor_loss, hl_Q_grad, hl_pi_grad, hl_neg_logp_pi, e_w, hl_log_et_r_scale = self._grads_hl()
            self.info_history['hl_critic_loss'].extend([hl_critic_loss] * hl_neg_logp_pi.shape[0])
            self.info_history['hl_actor_loss'].extend([hl_actor_loss] * hl_neg_logp_pi.shape[0])
            self._update_hl(hl_Q_grad, hl_pi_grad)
            hl_et_r_scale = np.exp(hl_log_et_r_scale)
            if self.et_clip:
                self.hl_et_r_history.extend(((np.clip((hl_et_r_scale * hl_neg_logp_pi), *(-1, 0))) * e_w).tolist())
            else:
                self.hl_et_r_history.extend(((hl_et_r_scale * hl_neg_logp_pi) * e_w).tolist())
            self.hl_logp_current = -hl_neg_logp_pi.mean()
            return hl_critic_loss, hl_actor_loss

    def _init_target_net(self):
        self.sess.run(self.init_target_net_op)

    def _init_hl_target_net(self):
        self.sess.run(self.init_hl_target_net_op)

    def update_target_net(self):
        self.sess.run(self.update_target_net_op)

    def update_hl_target_net(self):
        self.sess.run(self.update_hl_target_net_op)

    def clear_buffer(self):
        self.buffer.clear_buffer()

    def delete_buffer(self):
        del self.buffer

    def _vars(self, scope):
        res = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, scope=self.scope + '/' + scope)
        assert len(res) > 0
        return res

    def _global_vars(self, scope):
        res = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope=self.scope + '/' + scope)
        return res

    def _create_network(self, pretrain_weights, reuse=False):
        logger.info("Creating a SAC agent with action space %d x %s..." % (self.dimu, self.max_u))

        self.sess = tf.compat.v1.get_default_session()
        if self.sess is None:
            self.sess = tf.compat.v1.InteractiveSession()

        # running averages
        with tf.compat.v1.variable_scope('o_stats') as vs:
            if reuse:
                vs.reuse_variables()
            self.o_stats = Normalizer(self.dimo, self.norm_eps, self.norm_clip, sess=self.sess)
        with tf.compat.v1.variable_scope('g_stats') as vs:
            if reuse:
                vs.reuse_variables()
            self.g_stats = Normalizer(self.dimg, self.norm_eps, self.norm_clip, sess=self.sess)

        # mini-batch sampling.
        batch = self.staging_tf.get()
        batch_tf = OrderedDict([(key, batch[i])
                                for i, key in enumerate(self.stage_shapes.keys())])
        batch_tf['r_low'] = tf.reshape(batch_tf['r_low'], [-1, 1])
        batch_tf['r_high'] = tf.reshape(batch_tf['r_high'], [-1, 1])
        batch_tf['w_low'] = tf.reshape(batch_tf['w_low'], [-1, 1])
        batch_tf['w_high'] = tf.reshape(batch_tf['w_high'], [-1, 1])
        batch_tf['s'] = tf.reshape(batch_tf['s'], [-1, 1])
        batch_tf['myd'] = tf.reshape(batch_tf['myd'], [-1, 1])

        # mini-batch sampling. (high level)
        hl_batch = self.hl_staging_tf.get()
        hl_batch_tf = OrderedDict([(key, hl_batch[i])
                                   for i, key in enumerate(self.stage_shapes.keys())])
        hl_batch_tf['r_low'] = tf.reshape(hl_batch_tf['r_low'], [-1, 1])
        hl_batch_tf['r_high'] = tf.reshape(hl_batch_tf['r_high'], [-1, 1])
        hl_batch_tf['w_low'] = tf.reshape(hl_batch_tf['w_low'], [-1, 1])
        hl_batch_tf['w_high'] = tf.reshape(hl_batch_tf['w_high'], [-1, 1])
        hl_batch_tf['s'] = tf.reshape(hl_batch_tf['s'], [-1, 1])
        hl_batch_tf['myd'] = tf.reshape(hl_batch_tf['myd'], [-1, 1])

        # networks
        with tf.compat.v1.variable_scope('main') as vs:
            if reuse:
                vs.reuse_variables()
            self.main = self.create_actor_critic(batch_tf, net_type='main', **self.__dict__)
        with tf.compat.v1.variable_scope('target') as vs:
            if reuse:
                vs.reuse_variables()
            target_batch_tf = batch_tf.copy()
            target_batch_tf['o'] = batch_tf['o_2']
            target_batch_tf['g'] = batch_tf['g_2']
            self.target = self.create_actor_critic(
                target_batch_tf, net_type='target', **self.__dict__)
        assert len(self._vars("main")) == len(self._vars("target"))

        with tf.compat.v1.variable_scope('hl_main') as vs:
            if reuse:
                vs.reuse_variables()
            self.hl_main = self.create_actor_critic_high_policy(hl_batch_tf, net_type='main', **self.__dict__)
        with tf.compat.v1.variable_scope('hl_target') as vs:
            if reuse:
                vs.reuse_variables()
            hl_target_batch_tf = hl_batch_tf.copy()
            hl_target_batch_tf['o'] = hl_batch_tf['o_2']
            hl_target_batch_tf['g'] = hl_batch_tf['g_2']
            self.hl_target = self.create_actor_critic_high_policy(
                hl_target_batch_tf, net_type='target', **self.__dict__)
        assert len(self._vars("hl_main")) == len(self._vars("hl_target"))

        # intrinsic reward (ir) network for mutual information
        with tf.compat.v1.variable_scope('ir') as vs:
            if reuse:
                vs.reuse_variables()
            self.main_ir = self.create_discriminator(net_type='ir', **self.__dict__)

        # loss functions
        sk_grads_tf = tf.gradients(ys=tf.reduce_mean(input_tensor=self.main_ir.sk_tf), xs=self._vars('ir/skill_ds'))
        assert len(self._vars('ir/skill_ds')) == len(sk_grads_tf)
        self.sk_grad_tf = flatten_grads(grads=sk_grads_tf, var_list=self._vars('ir/skill_ds'))
        self.sk_adam = MpiAdam(self._vars('ir/skill_ds'), scale_grad_by_procs=False)

        sk_dual_grads_tf = tf.gradients(ys=tf.reduce_mean(input_tensor=self.main_ir.sk_lambda_tf), xs=self._vars('ir/skill_dual'))
        assert len(self._vars('ir/skill_dual')) == len(sk_dual_grads_tf)
        self.sk_dual_grad_tf = flatten_grads(grads=sk_dual_grads_tf, var_list=self._vars('ir/skill_dual'))
        if self.dual_lam_opt == 'adam':
            self.sk_dual_opt = MpiAdam(self._vars('ir/skill_dual'), scale_grad_by_procs=False)
        else:
            self.sk_dual_opt = MpiSgd(self._vars('ir/skill_dual'), scale_grad_by_procs=False)

        if self.dual_dist != 'l2':
            sk_dist_grads_tf = tf.gradients(ys=tf.reduce_mean(input_tensor=self.main_ir.sk_dist_tf), xs=self._vars('ir/skill_dist'))
            assert len(self._vars('ir/skill_dist')) == len(sk_dist_grads_tf)
            self.sk_dist_grad_tf = flatten_grads(grads=sk_dist_grads_tf, var_list=self._vars('ir/skill_dist'))
            self.sk_dist_adam = MpiAdam(self._vars('ir/skill_dist'), scale_grad_by_procs=False)

        target_Q_pi_tf = self.target.Q_pi_tf
        hl_target_Q_pi_tf = self.hl_target.Q_pi_tf
        clip_range = (-self.clip_return, self.clip_return if self.clip_pos_returns else np.inf)

        self.e_w_tf = batch_tf['e_w']
        self.hl_e_w_tf = hl_batch_tf['e_w']

        et_r_scale_init = tf.constant_initializer(np.log(self.et_r_scale))
        hl_et_r_scale_init = tf.constant_initializer(np.log(self.hl_et_r_scale))
        with tf.compat.v1.variable_scope('alpha', reuse=tf.compat.v1.AUTO_REUSE):
            self.log_et_r_scale_tf = tf.compat.v1.get_variable('log_et_r_scale', (), tf.float32,
                                                               initializer=et_r_scale_init)
            self.hl_log_et_r_scale_tf = tf.compat.v1.get_variable('hl_log_et_r_scale', (), tf.float32,
                                                                  initializer=hl_et_r_scale_init)
        et_r_scale = tf.exp(self.log_et_r_scale_tf)
        hl_et_r_scale = tf.exp(self.hl_log_et_r_scale_tf)

        target_tf = tf.clip_by_value(self.r_scale * batch_tf['r_low'] * batch_tf['r_w']
                                     + (tf.clip_by_value( self.sk_r_scale * batch_tf['s'], *(-1, 0)) if self.sk_clip else self.sk_r_scale * batch_tf['s']) * batch_tf['s_w']
                                     + (tf.clip_by_value( et_r_scale * self.main.neg_logp_pi_tf, *(-1, 0)) if self.et_clip else et_r_scale * self.main.neg_logp_pi_tf) * self.e_w_tf
                                     + self.gamma * target_Q_pi_tf * (1 - batch_tf['myd']), *clip_range)
        hl_target_tf = tf.clip_by_value(self.hl_r_scale * hl_batch_tf['r_high'] * hl_batch_tf['r_w']
                                        + (tf.clip_by_value(hl_et_r_scale * self.hl_main.neg_logp_pi_tf, *(-1, 0))
                                           if self.et_clip else hl_et_r_scale * self.hl_main.neg_logp_pi_tf) * self.hl_e_w_tf
                                        + self.gamma * hl_target_Q_pi_tf * (1 - hl_batch_tf['myd']),
                                        *clip_range)

        self.td_error_tf = tf.stop_gradient(target_tf) - self.main.Q_tf
        self.errors_tf = tf.square(self.td_error_tf)
        self.errors_tf = tf.reduce_mean(input_tensor=batch_tf['w_low'] * self.errors_tf)
        self.Q_loss_tf = tf.reduce_mean(input_tensor=self.errors_tf)

        self.pi_loss_tf = -tf.reduce_mean(input_tensor=self.main.Q_pi_tf)
        self.pi_loss_tf += self.action_l2 * tf.reduce_mean(input_tensor=tf.square(self.main.pi_tf / self.max_u))

        self.hl_td_error_tf = tf.stop_gradient(hl_target_tf) - self.hl_main.Q_tf
        self.hl_errors_tf = tf.square(self.hl_td_error_tf)
        self.hl_errors_tf = tf.reduce_mean(input_tensor=hl_batch_tf['w_high'] * self.hl_errors_tf)
        self.hl_Q_loss_tf = tf.reduce_mean(input_tensor=self.hl_errors_tf)

        self.hl_pi_loss_tf = hl_et_r_scale * self.hl_main.logp_pi_tf + -tf.reduce_mean(input_tensor=self.hl_main.Q_pi_tf)

        Q_grads_tf = tf.gradients(ys=self.Q_loss_tf, xs=self._vars('main/Q'))
        pi_grads_tf = tf.gradients(ys=self.pi_loss_tf, xs=self._vars('main/pi'))
        assert len(self._vars('main/Q')) == len(Q_grads_tf)
        assert len(self._vars('main/pi')) == len(pi_grads_tf)
        self.Q_grad_tf = flatten_grads(grads=Q_grads_tf, var_list=self._vars('main/Q'))
        self.pi_grad_tf = flatten_grads(grads=pi_grads_tf, var_list=self._vars('main/pi'))

        # optimizers
        self.Q_adam = MpiAdam(self._vars('main/Q'), scale_grad_by_procs=False)
        self.pi_adam = MpiAdam(self._vars('main/pi'), scale_grad_by_procs=False)

        self.main_vars = self._vars('main/Q') + self._vars('main/pi')
        self.target_vars = self._vars('target/Q') + self._vars('target/pi')

        hl_Q_grads_tf = tf.gradients(ys=self.hl_Q_loss_tf, xs=self._vars('hl_main/Q'))
        hl_pi_grads_tf = tf.gradients(ys=self.hl_pi_loss_tf, xs=self._vars('hl_main/pi'))
        assert len(self._vars('hl_main/Q')) == len(hl_Q_grads_tf)
        assert len(self._vars('hl_main/pi')) == len(hl_pi_grads_tf)
        self.hl_Q_grad_tf = flatten_grads(grads=hl_Q_grads_tf, var_list=self._vars('hl_main/Q'))
        self.hl_pi_grad_tf = flatten_grads(grads=hl_pi_grads_tf, var_list=self._vars('hl_main/pi'))
        self.hl_Q_adam = MpiAdam(self._vars('hl_main/Q'), scale_grad_by_procs=False)
        self.hl_pi_adam = MpiAdam(self._vars('hl_main/pi'), scale_grad_by_procs=False)
        self.hl_main_vars = self._vars('hl_main/Q') + self._vars('hl_main/pi')
        self.hl_target_vars = self._vars('hl_target/Q') + self._vars('hl_target/pi')

        # polyak averaging
        self.init_target_net_op = list(
            map(lambda v: v[0].assign(v[1]), zip(self.target_vars, self.main_vars)))
        self.update_target_net_op = list(
            map(lambda v: v[0].assign(self.polyak * v[0] + (1. - self.polyak) * v[1]),
                zip(self.target_vars, self.main_vars)))
        self.init_hl_target_net_op = list(
            map(lambda v: v[0].assign(v[1]), zip(self.hl_target_vars, self.hl_main_vars)))
        self.update_hl_target_net_op = list(
            map(lambda v: v[0].assign(self.polyak * v[0] + (1. - self.polyak) * v[1]),
                zip(self.hl_target_vars, self.hl_main_vars)))

        # initialize all variables
        tf.compat.v1.variables_initializer(self._global_vars('')).run()
        if pretrain_weights:
            load_weight(self.sess, pretrain_weights, [''])

        self._sync_optimizers()

    @staticmethod
    def _history_stat(reduction, history):
        """Reductions over an empty window: np.max and np.min raise, so report 0."""
        return reduction(history) if len(history) else 0.

    def logs(self, prefix='', is_policy_training=True, is_hl_policy_training=True):
        logs = []
        if is_policy_training:
            logs += [('sk_reward/mean', self._history_stat(np.mean, self.sk_r_history))]
            logs += [('sk_reward/std', self._history_stat(np.std, self.sk_r_history))]
            logs += [('sk_reward/max', self._history_stat(np.max, self.sk_r_history))]
            logs += [('sk_reward/min', self._history_stat(np.min, self.sk_r_history))]

            logs += [('et_reward/mean', self._history_stat(np.mean, self.et_r_history))]
            logs += [('et_reward/std', self._history_stat(np.std, self.et_r_history))]
            logs += [('et_reward/max', self._history_stat(np.max, self.et_r_history))]
            logs += [('et_reward/min', self._history_stat(np.min, self.et_r_history))]
            logs += [('et_train/logp', self.logp_current)]
            logs += [('et_train/et_r_scale', self.et_r_scale_current)]

            logs += [('loss/actor_loss', self._history_stat(np.mean, self.info_history['actor_loss']))]
            logs += [('loss/critic_loss', self._history_stat(np.mean, self.info_history['critic_loss']))]
            # high level policy
            if is_hl_policy_training:
                logs += [('hl_et_reward/mean', self._history_stat(np.mean, self.hl_et_r_history))]
                logs += [('hl_et_reward/std', self._history_stat(np.std, self.hl_et_r_history))]
                logs += [('hl_et_reward/max', self._history_stat(np.max, self.hl_et_r_history))]
                logs += [('hl_et_reward/min', self._history_stat(np.min, self.hl_et_r_history))]
                logs += [('hl_et_train/logp', self.hl_logp_current)]
                logs += [('loss/hl_actor_loss', self._history_stat(np.mean, self.info_history['hl_actor_loss']))]
                logs += [('loss/hl_critic_loss', self._history_stat(np.mean, self.info_history['hl_critic_loss']))]
            logs += [('sk_dual/sk_lambda', np.exp(self.sess.run(self.main_ir.log_sk_lambda)))]
            logs += [('sk_dual/cst_twoside_mean', self._history_stat(np.mean, self.info_history['cst_twoside']))]
            logs += [('sk_dual/cst_oneside_mean', self._history_stat(np.mean, self.info_history['cst_oneside']))]
        if self.dual_dist != 'l2':
            logs += [('sk_dual/sk_cst_dist', self._history_stat(np.mean, self.info_history['sk_cst_dist']))]
            logs += [('sk_dual/sk_dist', self._history_stat(np.mean, self.info_history['sk_dist']))]

        if prefix != '' and not prefix.endswith('/'):
            return [(prefix + '/' + key, val) for key, val in logs]
        else:
            return logs

    @staticmethod
    def _weight_file(directory, var):
        return os.path.join(directory, var.name.replace('/', '_').replace(':', '_') + '.npy')

    def save_weights(self, directory):
        """Writes every variable of the agent, the normalizer statistics included."""
        if not os.path.exists(directory):
            os.makedirs(directory)
        for var in self._global_vars(''):
            np.save(self._weight_file(directory, var), self.sess.run(var))

    def load_weights(self, directory):
        """Restores the trained weights only; see load_checkpoint to resume a run."""
        for var in tf.compat.v1.trainable_variables():
            file_path = self._weight_file(directory, var)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Weight file for variable '{var.name}' not found: {file_path}")
            self.sess.run(var.assign(np.load(file_path)))

    def _optimizers(self):
        """Name -> optimizer, for every optimizer whose state a resume has to restore."""
        optimizers = {'Q_adam': self.Q_adam, 'pi_adam': self.pi_adam,
                      'hl_Q_adam': self.hl_Q_adam, 'hl_pi_adam': self.hl_pi_adam,
                      'sk_adam': self.sk_adam, 'sk_dual_opt': self.sk_dual_opt}
        if self.dual_dist != 'l2':
            optimizers['sk_dist_adam'] = self.sk_dist_adam
        return optimizers

    def save_checkpoint(self, directory, epoch):
        """Everything a resume needs except the replay buffer, which refills on its own."""
        self.save_weights(directory)
        state = {'epoch': epoch}
        for name, opt in self._optimizers().items():
            state[name + '/t'] = opt.t
            for moment in ('m', 'v'):  # MpiSgd carries neither
                if hasattr(opt, moment):
                    state[f'{name}/{moment}'] = getattr(opt, moment)
        np.savez(os.path.join(directory, 'optimizers.npz'), **state)

    def load_checkpoint(self, directory):
        """Restores what save_checkpoint wrote and returns the epoch it was written at."""
        for var in self._global_vars(''):
            file_path = self._weight_file(directory, var)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Weight file for variable '{var.name}' not found: {file_path}")
            self.sess.run(var.assign(np.load(file_path)))

        state = np.load(os.path.join(directory, 'optimizers.npz'))
        for name, opt in self._optimizers().items():
            opt.t = int(state[name + '/t'])
            for moment in ('m', 'v'):
                if hasattr(opt, moment):
                    setattr(opt, moment, state[f'{name}/{moment}'])
        return int(state['epoch'])

    def __getstate__(self):
        """Our policies can be loaded from pkl, but after unpickling you cannot continue training.
        """
        excluded_subnames = ['_tf', '_op', '_vars', '_adam', '_sgd', 'buffer', 'sess', '_stats',
                             'main', 'target', 'lock', 'sample_transitions',
                             'stage_shapes', 'create_actor_critic', 'create_discriminator', '_history']

        state = {k: v for k, v in self.__dict__.items() if all([not subname in k for subname in excluded_subnames])}
        state['buffer_size'] = self.buffer_size
        state['hl_buffer_size'] = self.hl_buffer_size
        state['tf'] = self.sess.run([x for x in self._global_vars('') if 'buffer' not in x.name])
        return state

    def __setstate__(self, state):
        if 'sample_transitions' not in state:
            # We don't need this for playing the policy.
            state['sample_transitions'] = None
        if 'env_name' not in state:
            state['env_name'] = 'FetchPickAndPlace-v1'
        if 'network_class_discriminator' not in state:
            state['network_class_discriminator'] = 'baselines.her.discriminator:Discriminator'
        if 'sk_r_scale' not in state:
            state['sk_r_scale'] = 1
        if 'sk_lr' not in state:
            state['sk_lr'] = 0.001
        if 'et_r_scale' not in state:
            state['et_r_scale'] = 1
        if 'load_weight' not in state:
            state['load_weight'] = None
        if 'pretrain_weights' not in state:
            state['pretrain_weights'] = None

        self.__init__(**state)
        # set up stats (they are overwritten in __init__)
        for k, v in state.items():
            if k[-6:] == '_stats':
                self.__dict__[k] = v
        # load TF variables
        vars = [x for x in self._global_vars('') if 'buffer' not in x.name]
        assert (len(vars) == len(state["tf"]))
        node = [tf.compat.v1.assign(var, val) for var, val in zip(vars, state["tf"])]
        self.sess.run(node)
