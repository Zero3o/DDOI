import tensorflow as tf

from baselines.her.util import store_args, snn
import numpy as np

class Discriminator:
    @store_args
    def __init__(self, **kwargs):
        """The skill discriminator and the dual objective that keeps it Lipschitz."""

        self.o_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimo))
        self.o2_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimo))
        self.z_tf = tf.compat.v1.placeholder(tf.float32, shape=(None, self.dimz))
        obs_focus = self.o_tf
        obs2_focus = self.o2_tf

        with tf.compat.v1.variable_scope('skill_dual', reuse=tf.compat.v1.AUTO_REUSE):
            sk_lambda_init = tf.constant_initializer(np.log(self.dual_init_lambda))
            self.log_sk_lambda = tf.compat.v1.get_variable('lam/log_sk_lambda', (), tf.float32, initializer=sk_lambda_init)
        with tf.compat.v1.variable_scope('skill_dist', reuse=tf.compat.v1.AUTO_REUSE):
            if self.dual_dist == 'l2':
                pass
            elif self.dual_dist == 's2_from_s':
                dims2 = obs2_focus.shape[1]
                self.s2_mean_tf = snn(obs_focus, [int(self.hidden / 2)] * self.layers + [dims2], name='s2_mean')
                self.s2_log_std_tf = snn(obs_focus, [int(self.hidden / 2)] * self.layers + [dims2], name='s2_log_std')
                self.s2_clamped_log_std_tf = tf.clip_by_value(self.s2_log_std_tf, -13.8155, 1000)
                self.s2_clamped_std_tf = tf.exp(self.s2_clamped_log_std_tf)
                # Predict delta_s
                self.sk_dist_tf = tf.math.reduce_sum(input_tensor=(tf.abs(self.s2_mean_tf - (obs2_focus - obs_focus)) / self.s2_clamped_std_tf) ** 2 + self.s2_clamped_std_tf, axis=1)

        with tf.compat.v1.variable_scope('skill_ds', reuse=tf.compat.v1.AUTO_REUSE):
            self.mean_tf = snn(obs_focus, [int(self.hidden / 2)] * self.layers + [self.dimz], name='mean')
            self.mean2_tf = snn(obs2_focus, [int(self.hidden / 2)] * self.layers + [self.dimz], name='mean')
            self.mean_diff_tf = self.mean2_tf - self.mean_tf
            self.sk_tf = -tf.math.reduce_sum(input_tensor=self.mean_diff_tf * self.z_tf, axis=1)
            self.sk_r_tf = -1 * self.sk_tf

            x = obs_focus
            y = obs2_focus
            phi_x = self.mean_tf
            phi_y = self.mean2_tf

            if self.dual_dist == 'l2':
                self.cst_dist = tf.reduce_mean(tf.square(y - x), axis=1)
            elif self.dual_dist == 's2_from_s':
                self.scaling_factor = 1. / (self.s2_clamped_std_tf)
                self.geo_mean = tf.exp(tf.reduce_mean(tf.math.log(self.scaling_factor), axis=1, keepdims=True))
                self.normalized_scaling_factor = (self.scaling_factor / self.geo_mean) ** 2
                self.cst_dist = tf.reduce_mean(tf.abs(self.s2_mean_tf - (obs2_focus - obs_focus)) ** 2 * self.normalized_scaling_factor, axis=1)

            self.phi_dist = tf.reduce_mean(tf.square(phi_y - phi_x), axis=1)

            self.cst_twoside = self.cst_dist - self.phi_dist
            self.cst_oneside = tf.minimum(self.dual_slack, self.cst_twoside)
            self.cst_penalty = -tf.stop_gradient(tf.exp(self.log_sk_lambda)) * self.cst_oneside
            self.sk_lambda_tf = self.log_sk_lambda * tf.stop_gradient(self.cst_oneside)
            self.sk_tf = self.sk_tf + self.cst_penalty
