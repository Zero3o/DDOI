import tensorflow as tf

from baselines.her.actor_critic import ActorCriticBase
from baselines.her.util import store_args


class DecomposedActorCritic(ActorCriticBase):
    @store_args
    def __init__(self, inputs_tf, dimu, max_u, dimz_robot, o_full_stats, hidden, layers,
                 **kwargs):
        """Low-level actor-critic network of the decomposed agent.

        Args:
            inputs_tf (dict of tensors): o_full, o_object, z_robot, z_object and u
            dimu (int): the dimension of the actions
            max_u (float): the maximum magnitude of actions; action outputs are scaled
                accordingly
            dimz_robot (int): the dimension of the robot skill z_r (0 drops it)
            o_full_stats (baselines.her.Normalizer): normalizer for the shared observation
            hidden (int): number of hidden units in each hidden layer
            layers (int): number of hidden layers
        """
        self.o_full_tf = inputs_tf['o_full']
        self.o_object_tf = inputs_tf['o_object']

        self.z_robot_tf = inputs_tf['z_robot']
        self.z_object_tf = inputs_tf['z_object']

        self.u_tf = inputs_tf['u']  # criticized by Q_tf

        o_full = self.o_full_stats.normalize(self.o_full_tf)

        z_robot = self.z_robot_tf if self.dimz_robot > 0 else tf.zeros_like(o_full[:, :0])
        z_object = self.z_object_tf

        self._build([o_full, z_robot, z_object], dim_pi=self.dimu, action_tf=self.u_tf,
                    scale=self.max_u)


class DecomposedHighActorCritic(ActorCriticBase):
    @store_args
    def __init__(self, inputs_tf, dimz_robot, dimz_object, o_full_stats, g_object_stats,
                 hidden, layers, **kwargs):
        """High-level actor-critic network of the decomposed agent.

        Args:
            inputs_tf (dict of tensors): o_full, z_robot, z_object and g_object
            dimz_robot (int): the dimension of the robot skill z_r (0 drops it)
            dimz_object (int): the dimension of the object skill z_o
            o_full_stats (baselines.her.Normalizer): normalizer for the shared observation
            g_object_stats (baselines.her.Normalizer): normalizer for high-level goals
            hidden (int): number of hidden units in each hidden layer
            layers (int): number of hidden layers
        """
        self.o_full_tf = inputs_tf['o_full']

        self.z_robot_tf = inputs_tf['z_robot']
        self.z_object_tf = inputs_tf['z_object']

        self.g_object_tf = inputs_tf['g_object']

        z_robot = self.z_robot_tf if self.dimz_robot > 0 else tf.zeros_like(self.z_object_tf[:, :0])
        z_object = self.z_object_tf

        o_full = self.o_full_stats.normalize(self.o_full_tf)
        g_object = self.g_object_stats.normalize(self.g_object_tf)

        self._build([o_full, g_object], dim_pi=self.dimz_robot + self.dimz_object,
                    action_tf=tf.concat(axis=1, values=[z_robot, z_object]))
