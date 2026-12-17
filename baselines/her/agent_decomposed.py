from collections import OrderedDict
import numpy as np
import tensorflow as tf
from baselines import logger
from baselines.her.util import flatten_grads, transitions_in_episode_batch, dims_to_shapes
from baselines.her.normalizer import Normalizer
from baselines.her.replay_buffer_decomposed import DecomposedReplayBuffer
from baselines.her.agent import HierarchicalAgent
from baselines.common.mpi_adam import MpiAdam
from baselines.common.mpi_sgd import MpiSgd

tf.compat.v1.disable_eager_execution()

class DecomposedHierarchicalAgent(HierarchicalAgent):
    def _init_dims(self):
        self.dimo_robot = self.input_dims['o_robot']
        self.dimo_object = self.input_dims['o_object']
        self.dimz_robot = self.input_dims['z_robot']
        self.dimz_object = self.input_dims['z_object']
        self.dimg_object = self.input_dims['g_object']
        self.dimo_full = self.input_dims['o_full']

    def _next_state_keys(self):
        return ['o_full', 'o_robot', 'o_object', 'g_object']

    def _build_networks(self, reuse):
        # the decomposed agent is never built from a pickle, so it never reuses
        self._create_network()

    def _create_buffers(self):
        self.buffer = self.create_buffer(level='low')
        self.hl_buffer = self.create_buffer(level='high')

    def _random_skill(self, n):  # assume continuous
        return np.random.randn(n, self.dimz_robot + self.dimz_object)

    def _preprocess_og(self, o_full, o_robot, o_object, g_object):
        o_full = np.clip(o_full, -self.clip_obs, self.clip_obs)
        o_robot = np.clip(o_robot, -self.clip_obs, self.clip_obs)
        o_object = np.clip(o_object, -self.clip_obs, self.clip_obs)
        g_object = np.clip(g_object, -self.clip_obs, self.clip_obs)
        return o_full, o_robot, o_object, g_object

    def get_actions(self, o_full, o_robot, o_object, z_robot, z_object, g_object, noise_eps=0.,
                    random_eps=0.,
                    use_target_net=False, compute_Q=False, exploit=False):
        o_full, o_robot, o_object, g_object = self._preprocess_og(o_full, o_robot, o_object, g_object)
        policy = self.target if use_target_net else self.main
        vals = [policy.mu_tf]

        if compute_Q:
            vals += [policy.Q_pi_tf]

        feed = {
            policy.o_full_tf: o_full.reshape(-1, self.dimo_full),
            policy.o_object_tf: o_object.reshape(-1, self.dimo_object),
            policy.z_object_tf: z_object.reshape(-1, self.dimz_object),
        }
        if self.dimz_robot > 0:
            feed[policy.z_robot_tf] = z_robot.reshape(-1, self.dimz_robot)

        ret = self.sess.run(vals, feed_dict=feed)

        # action postprocessing
        u = ret[0]
        noise = noise_eps * self.max_u * np.random.randn(*u.shape)  # gaussian noise
        u += noise
        u = np.clip(u, -self.max_u, self.max_u)
        u += np.random.binomial(1, random_eps, u.shape[0]).reshape(-1, 1) * (
                self._random_action(u.shape[0]) - u)  # eps-greedy
        if u.shape[0] == 1:
            u = u[0]
        u = u.copy()
        ret[0] = u

        if len(ret) == 1:
            return ret[0]
        else:
            return ret

    def get_skill(self, o_full, o_robot, o_object, g_object, noise_eps=0.,
                  random_eps=0., use_target_net=False, compute_Q=False, exploit=False):
        o_full, o_robot, o_object, g_object = self._preprocess_og(o_full, o_robot, o_object, g_object)
        high_level_policy = self.hl_target if use_target_net else self.hl_main
        vals = [high_level_policy.mu_tf]

        if compute_Q:
            vals += [high_level_policy.Q_pi_tf]

        feed = {
            high_level_policy.o_full_tf: o_full.reshape(-1, self.dimo_full),
            high_level_policy.z_object_tf: np.zeros((o_full.size // self.dimo_full, self.dimz_object), dtype=np.float32),
            high_level_policy.g_object_tf: g_object.reshape(-1, self.dimg_object)
        }
        if self.dimz_robot > 0:
            feed[high_level_policy.z_robot_tf] = np.zeros((o_full.size // self.dimo_full, self.dimz_robot), dtype=np.float32)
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
                       'o_full', 'o_robot', 'o_object', 'g_object' and 'ag_object'
                       are of size T+1, the others of size T
        """

        episode_batch['s'] = np.empty([episode_batch['o_robot'].shape[0], 1])
        if use_hl_policy:
            episode_batch['o_full_2'] = episode_batch['o_full'][:, 1:, :]
            episode_batch['g_object_2'] = episode_batch['g_object'][:, 1:, :]
            self.hl_buffer.store_episode(episode_batch)
        else:
            self.buffer.store_episode(episode_batch)

        if update_stats:
            # add transitions to normalizer
            episode_batch['o_full_2'] = episode_batch['o_full'][:, 1:, :]
            episode_batch['o_robot_2'] = episode_batch['o_robot'][:, 1:, :]
            episode_batch['o_object_2'] = episode_batch['o_object'][:, 1:, :]
            episode_batch['ag_object_2'] = episode_batch['ag_object'][:, 1:, :]
            num_normalizing_transitions = transitions_in_episode_batch(episode_batch)

            transitions = self.sample_transitions(self, False, episode_batch, num_normalizing_transitions, 0)

            o_full = transitions['o_full']
            o_robot, o_object = transitions['o_robot'], transitions['o_object']
            g_object = transitions['g_object']
            transitions['o_full'], transitions['o_robot'], transitions['o_object'], transitions['g_object'] \
                = self._preprocess_og(o_full, o_robot, o_object, g_object)

            self.o_full_stats.update(transitions['o_full'])
            self.g_object_stats.update(transitions['g_object'])

            self.o_full_stats.recompute_stats()
            self.g_object_stats.recompute_stats()

    def _sync_optimizers(self):
        self.Q_adam.sync()
        self.pi_adam.sync()
        self.hl_Q_adam.sync()
        self.hl_pi_adam.sync()
        self.sk_adam.sync()
        for opt in self.sk_dual_opt.values():
            opt.sync()
        if self.dual_dist != 'l2':
            for adam in self.sk_dist_adam.values():
                adam.sync()
        if 'robot_disc' in self.skill_scope:
            self.latent_dynamics_opt.sync()

    def _optimizers(self):
        optimizers = {'Q_adam': self.Q_adam, 'pi_adam': self.pi_adam,
                      'hl_Q_adam': self.hl_Q_adam, 'hl_pi_adam': self.hl_pi_adam,
                      'sk_adam': self.sk_adam}
        for scope, opt in self.sk_dual_opt.items():
            optimizers[f'sk_dual_opt/{scope}'] = opt
        if self.dual_dist != 'l2':
            for scope, adam in self.sk_dist_adam.items():
                optimizers[f'sk_dist_adam/{scope}'] = adam
        if 'robot_disc' in self.skill_scope:
            optimizers['latent_dynamics_opt'] = self.latent_dynamics_opt
        return optimizers

    def _grads_sk(self, o_robot_s_batch, o_object_s_batch, o2_robot_s_batch, o2_object_s_batch,
                  z_robot_s_batch, z_object_s_batch):
        run_list = [self.main_ir.sk_tf, self.sk_grad_tf]
        for lb_tf, dg_tf in zip(self.main_ir.sk_lambda_tf.values(), self.sk_dual_grad_tf.values()):
            run_list.extend([lb_tf, dg_tf])
        feed_dict={
            self.main_ir.y_tf: o_object_s_batch, self.main_ir.d_tf: o_robot_s_batch,
            self.main_ir.y2_tf: o2_object_s_batch, self.main_ir.d2_tf: o2_robot_s_batch,
            self.main_ir.zs_tf: z_object_s_batch,
        }
        if self.dimz_robot > 0:
            feed_dict[self.main_ir.zp_tf] = z_robot_s_batch

        result = self.sess.run(run_list, feed_dict)

        final_result = [result[0], result[1]]

        sk_lambda_tf_results = result[2:10:2]
        sk_dual_grad_tf_results = result[3:10:2]

        sk_lambda_tf_dict = {str(key): value for key, value in zip(self.main_ir.sk_lambda_tf, sk_lambda_tf_results)}
        sk_dual_grad_tf_dict = {str(key): value for key, value in
                                zip(self.sk_dual_grad_tf, sk_dual_grad_tf_results)}

        final_result.append(sk_lambda_tf_dict)
        final_result.append(sk_dual_grad_tf_dict)

        return final_result

    def _grads_sk_dist(self, scope, o_robot_s_batch, o_object_s_batch, z_robot_s_batch, z_object_s_batch,
                       o2_robot_s_batch, o2_object_s_batch, add_dict):
        sk_disc = self.main_ir
        feed_dict = {sk_disc.y_tf: o_object_s_batch, sk_disc.d_tf: o_robot_s_batch,
                     sk_disc.y2_tf: o2_object_s_batch, sk_disc.d2_tf: o2_robot_s_batch,
                     sk_disc.zs_tf: z_object_s_batch}
        if self.dimz_robot > 0:
            feed_dict[sk_disc.zp_tf] = z_robot_s_batch

        if self.dual_dist == 's2_from_s':
            sk_dist, sk_dist_grad, sk_cst_dist = self.sess.run(
                [sk_disc.sk_dist_tf[scope], self.sk_dist_grad_tf[scope], sk_disc.cst_dist[scope]],
                feed_dict=feed_dict)
        self.info_history['cst_dist_' + scope].extend(sk_cst_dist)
        self.info_history['sk_dist_' + scope].extend(sk_dist)

        return sk_dist, sk_dist_grad

    def _grads_latent_dynamics(self, o_robot_s_batch, o2_robot_s_batch, o_object_s_batch, z_robot_s_batch, z_object_s_batch):
        feed_dict = {
            self.main_ir.y_tf: o_object_s_batch,
            self.main_ir.d_tf: o_robot_s_batch,
            self.main_ir.d2_tf: o2_robot_s_batch,
            self.main_ir.zs_tf: z_object_s_batch,
            self.main_ir.zp_tf: z_robot_s_batch,
        }

        latent_dynamics_loss, latent_dynamics_grad = self.sess.run([self.main_ir.latent_dynamics_loss, self.latent_dynamics_grads_tf], feed_dict=feed_dict)
        return latent_dynamics_loss, latent_dynamics_grad

    def sample_batch(self, ir, use_hl_buffer=False):

        buffer_to_sample = self.hl_buffer if use_hl_buffer else self.buffer
        batch_size_to_sample = self.hl_batch_size if use_hl_buffer else self.batch_size
        transitions = buffer_to_sample.sample(self, ir, batch_size_to_sample, self.sk_r_scale, use_hl_policy=use_hl_buffer, has_hl_policy=True)
        weights_low = np.ones_like(transitions['r_low']).copy()
        weights_high = np.ones_like(transitions['r_high']).copy()
        if ir:
            if self.sk_clip:
                self.sk_r_history.extend(((np.clip(self.sk_r_scale * transitions['s'], *(-1, 0))) * 1.00).tolist())
            else:
                self.sk_r_history.extend(((self.sk_r_scale * transitions['s']) * 1.00).tolist())
            self.gl_r_low_history.extend(self.r_scale * transitions['r_low'])
            self.gl_r_high_history.extend(self.r_scale * transitions['r_high'])

        o_full, o_full_2 = transitions['o_full'], transitions['o_full_2']
        o_robot, o_robot_2 = transitions['o_robot'], transitions['o_robot_2']
        o_object, o_object_2, g_object = transitions['o_object'], transitions['o_object_2'], transitions['g_object']
        transitions['o_full'], transitions['o_robot'], transitions['o_object'], transitions['g_object'] \
            = self._preprocess_og(o_full, o_robot, o_object, g_object)
        transitions['o_full_2'], transitions['o_robot_2'], transitions['o_object_2'], transitions['g_object_2'] \
            = self._preprocess_og(o_full_2, o_robot_2, o_object_2, g_object)

        transitions['w_low'] = weights_low.flatten().copy()
        transitions['w_high'] = weights_high.flatten().copy()
        transitions_batch = [transitions[key] for key in self.stage_shapes.keys()]

        return transitions_batch

    def run_sk(self, o_robot, o_object, z_robot, z_object, o2_robot=None, o2_object=None):
        feed_dict = {
            self.main_ir.y_tf: o_object, self.main_ir.d_tf: o_robot,
            self.main_ir.y2_tf: o2_object, self.main_ir.d2_tf: o2_robot,
            self.main_ir.zs_tf: z_object,
        }

        if self.dimz_robot > 0 :
            feed_dict[self.main_ir.zp_tf] = z_robot

        sk_r = self.sess.run(self.main_ir.sk_r_tf, feed_dict=feed_dict)
        return sk_r

    def train_sk(self, o_robot_s_batch, o_object_s_batch, o2_robot_s_batch, o2_object_s_batch,
                 z_robot_s_batch, z_object_s_batch, stage=True):
        result = self._grads_sk(o_robot_s_batch, o_object_s_batch, o2_robot_s_batch,
                                o2_object_s_batch, z_robot_s_batch, z_object_s_batch)
        sk, sk_grad, sk_lambdas, sk_dual_grads = result
        for opt, grad in zip(self.sk_dual_opt.values(), sk_dual_grads.values()):
            opt.update(grad, self.sk_lam_lr)
        self.sk_adam.update(sk_grad, self.sk_lr)
        return -sk.mean()

    def train_sk_dist(self, scope, o_robot_s_batch, o_object_s_batch, z_robot_s_batch, z_object_s_batch,
                      o2_robot_s_batch, o2_object_s_batch, add_dict, stage=True):
        sk_dist, sk_dist_grad = self._grads_sk_dist(scope, o_robot_s_batch, o_object_s_batch, z_robot_s_batch,
                                                    z_object_s_batch, o2_robot_s_batch, o2_object_s_batch,
                                                    add_dict)
        self.sk_dist_adam[scope].update(sk_dist_grad, self.sk_lr)
        return -sk_dist.mean()

    def train_latent_dynamics(self, o_robot_s_batch, o2_robot_s_batch, o_object_s_batch, z_robot_s_batch, z_object_s_batch, stage=True):
        latent_dynamics_loss, latent_dynamics_grad = self._grads_latent_dynamics(o_robot_s_batch, o2_robot_s_batch, o_object_s_batch, z_robot_s_batch, z_object_s_batch)
        self.latent_dynamics_opt.update(latent_dynamics_grad, self.latent_dynamics_lr)
        self.info_history['z_dyn_loss'].extend(latent_dynamics_loss)

        return latent_dynamics_loss.mean()

    def train(self, stage=True):
        if not self.buffer.current_size == 0:
            if stage:
                self.stage_batch(ir=True, use_hl_buffer=False)
            critic_loss, actor_loss, Q_grad, pi_grad, neg_logp_pi, e_w, log_et_r_scale = self._grads()
            self.info_history['critic_loss'].extend([critic_loss] * neg_logp_pi.shape[0])
            self.info_history['actor_loss'].extend([actor_loss] * neg_logp_pi.shape[0])
            self._update(Q_grad, pi_grad)

            et_r_scale = np.exp(log_et_r_scale)
            if self.et_clip:
                self.et_r_history.extend(((np.clip((et_r_scale * neg_logp_pi), *(-1, 0))) * e_w).tolist())
            else:
                self.et_r_history.extend(((et_r_scale * neg_logp_pi) * e_w).tolist())
            self.et_r_scale_current = et_r_scale
            self.logp_current = -neg_logp_pi.mean()

            return critic_loss, actor_loss

    def create_buffer(self, level='low'):
        assert level in ['low', 'high']
        input_shapes = dims_to_shapes(self.input_dims)

        buffer_shapes = {
            key: (self.T if (key != 'o_object' and key != 'o_robot' and key != 'o_full' and key != 'g_object') else self.T + 1, *input_shapes[key])
            for key, val in input_shapes.items()}
        buffer_shapes['ag_object'] = (self.T + 1, self.dimg_object)
        if level == 'high':
            buffer_shapes['o_full_2'] = (self.T, *input_shapes['o_full'])
            buffer_shapes['g_object_2'] = (self.T, *input_shapes['g_object'])

        buffer_shapes['myr_low'] = (self.T,)
        buffer_shapes['myr_high'] = (self.T,)
        buffer_shapes['myd'] = (self.T,)
        buffer_shapes['myv'] = (self.T,)
        buffer_size = (self.buffer_size // self.rollout_batch_size) * self.rollout_batch_size if level == 'low' \
            else (self.hl_buffer_size // self.rollout_batch_size) * self.rollout_batch_size
        return DecomposedReplayBuffer(buffer_shapes, buffer_size, self.T, self.sample_transitions)

    def _create_network(self):
        logger.info("Creating a SAC agent with action space %d x %s..." % (self.dimu, self.max_u))

        self.sess = tf.compat.v1.get_default_session()
        if self.sess is None:
            self.sess = tf.compat.v1.InteractiveSession()

        with tf.compat.v1.variable_scope('o_full_stats'):
            self.o_full_stats = Normalizer(self.dimo_full, self.norm_eps, self.norm_clip, sess=self.sess)
        with tf.compat.v1.variable_scope('g_object_stats'):
            self.g_object_stats = Normalizer(self.dimg_object, self.norm_eps, self.norm_clip, sess=self.sess)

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

        with tf.compat.v1.variable_scope('main'):
            self.main = self.create_actor_critic(batch_tf, net_type='main', **self.__dict__)

        with tf.compat.v1.variable_scope('target'):
            target_batch_tf = batch_tf.copy()
            target_batch_tf['o_full'] = batch_tf['o_full_2']
            target_batch_tf['o_object'] = batch_tf['o_object_2']
            target_batch_tf['g_object'] = batch_tf['g_object_2']
            self.target = self.create_actor_critic(
                target_batch_tf, net_type='target', **self.__dict__)

        assert len(self._vars("main")) == len(self._vars("target"))

        with tf.compat.v1.variable_scope('hl_main'):
            self.hl_main = self.create_actor_critic_high_policy(hl_batch_tf, net_type='main', **self.__dict__)
        with tf.compat.v1.variable_scope('hl_target'):
            hl_target_batch_tf = hl_batch_tf.copy()
            hl_target_batch_tf['o_full'] = hl_batch_tf['o_full_2']
            hl_target_batch_tf['g_object'] = hl_batch_tf['g_object_2']
            self.hl_target = self.create_actor_critic_high_policy(
                hl_target_batch_tf, net_type='target', **self.__dict__)

        assert len(self._vars("hl_main")) == len(self._vars("hl_target"))

        # intrinsic reward (ir) network for mutual information
        with tf.compat.v1.variable_scope('ir'):
            self.main_ir = self.create_discriminator(net_type='ir', **self.__dict__)

        # loss functions
        sk_grads_tf = tf.gradients(ys=tf.reduce_mean(input_tensor=self.main_ir.sk_tf), xs=self._vars('ir/skill_ds'))
        assert len(self._vars('ir/skill_ds')) == len(sk_grads_tf)
        self.sk_grad_tf = flatten_grads(grads=sk_grads_tf, var_list=self._vars('ir/skill_ds'))
        self.sk_adam = MpiAdam(self._vars('ir/skill_ds'), scale_grad_by_procs=False)

        self.sk_dual_grad_tf, self.sk_dual_opt = {}, {}
        self.sk_dist_grad_tf, self.sk_dist_adam = {}, {}
        for scope in self.skill_scope:
            if scope != 'robot_disc':
                fullscope = 'ir/skill_dual/' + scope
                sk_dual_grads_tf = tf.gradients(
                    ys=tf.reduce_mean(self.main_ir.sk_lambda_tf[scope]),
                    xs=self._vars(fullscope))
                assert len(self._vars(fullscope)) == len(sk_dual_grads_tf)
                self.sk_dual_grad_tf[scope] = flatten_grads(grads=sk_dual_grads_tf, var_list=self._vars(fullscope))
                if self.dual_lam_opt == 'adam':
                    self.sk_dual_opt[scope] = MpiAdam(self._vars(fullscope), scale_grad_by_procs=False)
                else:
                    self.sk_dual_opt[scope] = MpiSgd(self._vars(fullscope), scale_grad_by_procs=False)

                if self.dual_dist != 'l2':
                    fullscope = 'ir/skill_dist/' + scope
                    sk_dist_grads_tf = tf.gradients(ys=tf.reduce_mean(input_tensor=self.main_ir.sk_dist_tf[scope]),
                                                    xs=self._vars(fullscope))
                    assert len(self._vars(fullscope)) == len(sk_dist_grads_tf)
                    self.sk_dist_grad_tf[scope] = flatten_grads(grads=sk_dist_grads_tf, var_list=self._vars(fullscope))
                    self.sk_dist_adam[scope] = MpiAdam(self._vars(fullscope), scale_grad_by_procs=False)
            if scope == 'robot_disc':
                fullscope = 'ir/latent_dynamics/'
                latent_dynamics_grads_tf = tf.gradients(ys=self.main_ir.latent_dynamics_loss,xs=self._vars(fullscope))
                assert len(self._vars(fullscope)) == len(latent_dynamics_grads_tf)
                self.latent_dynamics_grads_tf = flatten_grads(grads=latent_dynamics_grads_tf, var_list=self._vars(fullscope))
                if self.dual_lam_opt == 'adam':
                    self.latent_dynamics_opt = MpiAdam(self._vars(fullscope), scale_grad_by_procs=False)
                else:
                    self.latent_dynamics_opt = MpiSgd(self._vars(fullscope), scale_grad_by_procs=False)

        target_Q_pi_tf = self.target.Q_pi_tf
        hl_target_Q_pi_tf = self.hl_target.Q_pi_tf
        clip_range = (-self.clip_return, self.clip_return if self.clip_pos_returns else np.inf)

        self.e_w_tf = batch_tf['e_w']
        self.hl_e_w_tf = hl_batch_tf['e_w']

        et_r_scale_init = tf.constant_initializer(np.log(self.et_r_scale))
        hl_et_r_scale_init = tf.constant_initializer(np.log(self.hl_et_r_scale))
        with tf.compat.v1.variable_scope('alpha', reuse=tf.compat.v1.AUTO_REUSE):
            self.log_et_r_scale_tf = tf.compat.v1.get_variable('log_et_r_scale', (), tf.float32, initializer=et_r_scale_init)
            self.hl_log_et_r_scale_tf = tf.compat.v1.get_variable('hl_log_et_r_scale', (), tf.float32, initializer=hl_et_r_scale_init)
        et_r_scale = tf.exp(self.log_et_r_scale_tf)
        hl_et_r_scale = tf.exp(self.hl_log_et_r_scale_tf)

        target_tf = tf.clip_by_value(self.r_scale * batch_tf['r_low'] * batch_tf['r_w']
                                     + (tf.clip_by_value(self.sk_r_scale * batch_tf['s'], *(-1, 0)) if self.sk_clip else self.sk_r_scale * batch_tf['s']) * batch_tf['s_w']
                                     + (tf.clip_by_value(et_r_scale * self.main.neg_logp_pi_tf, *(-1, 0)) if self.et_clip else et_r_scale * self.main.neg_logp_pi_tf) * self.e_w_tf
                                     + self.gamma * target_Q_pi_tf * (1 - batch_tf['myd']),
                                     *clip_range)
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

        tf.compat.v1.variables_initializer(self._global_vars('')).run()
        if self.weight_path:
            self.load_weights(self.weight_path)
            logger.info('Loaded weights from {}'.format(self.weight_path))

        with self.sess.as_default():
            self._sync_optimizers()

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
            for sc in self.skill_scope:
                if sc != 'robot_disc':
                    logs += [(f'sk_dual/{sc}_sk_lambda', np.exp(self.sess.run(self.main_ir.log_sk_lambda[sc])))]
                if sc == 'robot_disc':
                    logs += [('sk_dual/z_dyn_loss', self._history_stat(np.mean, self.info_history['z_dyn_loss']))]

        if self.dual_dist != 'l2':
            for sc in self.sk_dist_adam.keys():
                logs += [('sk_dual/sk_cst_dist_' + sc, self._history_stat(np.mean, self.info_history['cst_dist_' + sc]))]
                logs += [('sk_dual/sk_dist_' + sc, self._history_stat(np.mean, self.info_history['sk_dist_' + sc]))]

        if prefix != '' and not prefix.endswith('/'):
            return [(prefix + '/' + key, val) for key, val in logs]
        else:
            return logs

