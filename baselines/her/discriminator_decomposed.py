import tensorflow as tf

from baselines.her.util import store_args, snn
import numpy as np

class DecomposedDiscriminator:
    @store_args
    def __init__(self, **kwargs):
        """The object and robot skill discriminators and their dual objectives."""
        self.y_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimo_object))
        self.d_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimo_robot))

        self.y2_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimo_object))
        self.d2_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimo_robot))

        self.zs_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimz_object))
        self.zp_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimz_robot))

        if 'robot_disc' in self.skill_scope:
            self.dynamics_input_tf = tf.concat(axis=1, values=[self.d_tf, self.d2_tf, self.y_tf, self.zs_tf])

        self.sk_lambda_tf, self.log_sk_lambda = {}, {}
        self.sk_dist_tf, self.cst_dist = {}, {}
        self._sk_tf, self._sk_r_tf = {}, {}

        for scope in self.skill_scope:
            if scope == 'robot_disc':
                self._sk_tf[scope], self._sk_r_tf[scope], self.latent_dynamics_loss = self._create_network(scope)
            else:
                self._sk_tf[scope], self.sk_dist_tf[scope], self.log_sk_lambda[scope], self._sk_r_tf[scope], \
                    self.cst_dist[scope], _, _, self.sk_lambda_tf[scope] = self._create_network(scope)

        self.sk_tf = sum([self.weights[key] * self._sk_tf[key] for key in self.weights])
        self.sk_r_tf = sum([self.weights[key] * self._sk_r_tf[key] for key in self.weights])

    def _create_network(self, scope):
        if scope == 'object_disc':
            obs_focus = self.y_tf
            obs2_focus = self.y2_tf
            z_tf = self.zs_tf
            dimz = self.dimz_object
        elif scope == 'robot_disc':
            with tf.compat.v1.variable_scope('latent_dynamics/', reuse=tf.compat.v1.AUTO_REUSE):
                dimza = self.zp_tf.shape[1]

                discriminator = snn(self.dynamics_input_tf, [int(self.hidden / 2)] * self.layers + [dimza],
                                      name='latent_dynamics')
                discriminator_loss = tf.reduce_mean(tf.square(discriminator - self.zp_tf), axis=1)
                discriminator_loss = tf.tanh(discriminator_loss)
            sk_tf = tf.stop_gradient(self.robot_disc_weight * discriminator_loss)
            sk_r_tf = -1 * sk_tf
            return sk_tf, sk_r_tf, discriminator_loss

        else:
            assert False
        with tf.compat.v1.variable_scope('skill_dual/' + scope, reuse=tf.compat.v1.AUTO_REUSE):
            sk_lambda_init = tf.constant_initializer(np.log(self.dual_init_lambda))
            log_sk_lambda = tf.compat.v1.get_variable('lam/log_sk_lambda' + scope, (), tf.float32,
                                                      initializer=sk_lambda_init)
        with tf.compat.v1.variable_scope('skill_dist/' + scope, reuse=tf.compat.v1.AUTO_REUSE):
            if self.dual_dist == 'l2':
                sk_dist_tf = tf.constant(0.0)
            elif self.dual_dist == 's2_from_s':
                dims2 = obs2_focus.shape[1]
                s2_mean_tf = snn(obs_focus, [int(self.hidden / 2)] * self.layers + [dims2], name='s2_mean')
                s2_log_std_tf = snn(obs_focus, [int(self.hidden / 2)] * self.layers + [dims2], name='s2_log_std')
                s2_clamped_log_std_tf = tf.clip_by_value(s2_log_std_tf, -13.8155, 1000)
                s2_clamped_std_tf = tf.exp(s2_clamped_log_std_tf)

                # Predict delta_s
                sk_dist_tf = tf.math.reduce_sum(input_tensor=(tf.abs(
                    s2_mean_tf - (obs2_focus - obs_focus)) / s2_clamped_std_tf) ** 2 + s2_clamped_std_tf, axis=1)

        with tf.compat.v1.variable_scope('skill_ds/' + scope, reuse=tf.compat.v1.AUTO_REUSE):
            mean_tf = snn(obs_focus, [int(self.hidden / 2)] * self.layers + [dimz], name='mean')
            mean2_tf = snn(obs2_focus, [int(self.hidden / 2)] * self.layers + [dimz], name='mean')
            mean_diff_tf = mean2_tf - mean_tf
            sk_tf = -tf.math.reduce_sum(input_tensor=mean_diff_tf * z_tf, axis=1)
            sk_r_tf = -1 * sk_tf  # for target Q

            x = obs_focus
            y = obs2_focus
            phi_x = mean_tf
            phi_y = mean2_tf

            if self.dual_dist == 'l2':
                cst_dist = tf.reduce_mean(tf.square(y - x), axis=1)
            elif self.dual_dist == 's2_from_s':
                scaling_factor = 1. / (s2_clamped_std_tf)
                geo_mean = tf.exp(tf.reduce_mean(tf.math.log(scaling_factor), axis=1, keepdims=True))
                normalized_scaling_factor = (scaling_factor / geo_mean) ** 2
                cst_dist = tf.reduce_mean(
                    tf.abs(s2_mean_tf - (obs2_focus - obs_focus)) ** 2 * normalized_scaling_factor,
                    axis=1)

            phi_dist = tf.reduce_mean(tf.square(phi_y - phi_x), axis=1)

            cst_twoside = cst_dist - phi_dist
            cst_oneside = tf.minimum(self.dual_slack, cst_twoside)
            cst_penalty = -tf.stop_gradient(tf.exp(log_sk_lambda)) * cst_oneside
            sk_lambda_tf = log_sk_lambda * tf.stop_gradient(cst_oneside)
            sk_tf = sk_tf + cst_penalty

        return sk_tf, sk_dist_tf, log_sk_lambda, sk_r_tf, cst_dist, cst_twoside, cst_oneside, sk_lambda_tf
