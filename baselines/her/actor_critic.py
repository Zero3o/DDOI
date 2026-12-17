import tensorflow as tf

from baselines.her.util import store_args, nn, mlp_gaussian_policy, apply_squashing_func


class ActorCriticBase:
    """Base actor-critic network."""

    def _build(self, features, dim_pi, action_tf, scale=1.):
        """Build the policy and Q networks.

        Args:
            features (list of tensors): concatenated to form the network input
            dim_pi (int): the dimension of the policy output
            action_tf (tensor): the action the critic evaluates in Q_tf
            scale (float): the maximum magnitude of the policy output
        """
        with tf.compat.v1.variable_scope('pi'):
            input_pi = tf.concat(axis=1, values=features)
            mu, pi, logp_pi = mlp_gaussian_policy(input_pi, dim_pi, self.hidden, self.layers)
            mu, pi, self.logp_pi_tf = apply_squashing_func(mu, pi, logp_pi)
            self.mu_tf = mu * scale
            self.pi_tf = pi * scale
            self.neg_logp_pi_tf = - self.logp_pi_tf

        with tf.compat.v1.variable_scope('Q'):
            input_Q = tf.concat(axis=1, values=features + [self.pi_tf / scale])
            self.Q_pi_tf = nn(input_Q, [self.hidden] * self.layers + [1])
            input_Q = tf.concat(axis=1, values=features + [action_tf / scale])
            self.Q_tf = nn(input_Q, [self.hidden] * self.layers + [1], reuse=True)


class ActorCritic(ActorCriticBase):
    @store_args
    def __init__(self, inputs_tf, dimu, max_u, o_stats, hidden, layers, **kwargs):
        """Low-level actor-critic network.

        Args:
            inputs_tf (dict of tensors): the observation (o), the skill (z) and the
                action (u)
            dimu (int): the dimension of the actions
            max_u (float): the maximum magnitude of actions; action outputs are scaled
                accordingly
            o_stats (baselines.her.Normalizer): normalizer for observations
            hidden (int): number of hidden units in each hidden layer
            layers (int): number of hidden layers
        """
        self.o_tf = inputs_tf['o']
        self.z_tf = inputs_tf['z']
        self.u_tf = inputs_tf['u']

        o = self.o_stats.normalize(self.o_tf)
        z = self.z_tf

        self._build([o, z], dim_pi=self.dimu, action_tf=self.u_tf, scale=self.max_u)


class HighActorCritic(ActorCriticBase):
    @store_args
    def __init__(self, inputs_tf, dimz, o_stats, g_stats, hidden, layers, **kwargs):
        """High-level actor-critic network.

        Args:
            inputs_tf (dict of tensors): the observation (o), the skill (z) and the goal (g)
            dimz (int): the dimension of the skill
            o_stats (baselines.her.Normalizer): normalizer for observations
            g_stats (baselines.her.Normalizer): normalizer for goals
            hidden (int): number of hidden units in each hidden layer
            layers (int): number of hidden layers
        """
        self.o_tf = inputs_tf['o']
        self.z_tf = inputs_tf['z']
        self.g_tf = inputs_tf['g']

        o = self.o_stats.normalize(self.o_tf)
        g = self.g_stats.normalize(self.g_tf)

        self._build([o, g], dim_pi=self.dimz, action_tf=self.z_tf)
