
# ===== CELL 1 =====
%pip install git+https://github.com/deepmind/dm-haiku
%pip install jaxopt
%pip install optax

# ===== CELL 2 =====
# Set-up google drive
from google.colab import drive
drive.mount('/content/drive')

# ===== CELL 3 =====
%cd /content/drive/MyDrive/My Research/Markov Exchange Economy

# ===== CELL 5 =====
# Import packages
from typing import NamedTuple, Callable, Dict, List, Tuple
import functools
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import haiku as hk
import numpy as np
import optax
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time
from itertools import product
import pickle
from flax import struct
from mynetworks import *
from myjaxutil import *
import os


#Set seed
SEED = 42
ZERO_CLIP_MIN = 1e-4

# ===== CELL 7 =====
class TrainState(NamedTuple):
    """
    A class that stores the state of the training.

    Attributes:
    -----------
    optimizer: optax.TransformUpdateFn
        The optimizer function used for updating the parameters.
    state: optax.OptState
        The optimizer state.
    """

    update: optax.TransformUpdateFn
    state: optax.OptState


def init_optimiser(lr, params, name="adam", **kwargs):
    """
    Initializes an optimizer.

    Parameters:
    -----------
    lr: float
        The learning rate.
    params: Any
        The parameters to be optimized.
    name: str
        The name of the optimizer. Default is "adam".

    Returns:
    --------
    TrainState
        The state of the training.
    """
    if name == "sgd":
        optimizer = optax.sgd(lr, **kwargs)
    elif name == "adam":
        optimizer = optax.adam(lr, **kwargs)
    elif name == "rmsprop":
        optimizer = optax.rmsprop(lr, **kwargs)
    elif name == "optimistic_gradient_descent":
        optimizer = optax.optimistic_gradient_descent(lr, **kwargs)
    else:
        raise ValueError(f"Invalid optimizer name: {name}")

    opt_init, opt_update = optimizer
    opt_state = opt_init(params)
    return TrainState(opt_update, opt_state)


def minimize(
    f, x0, proj=lambda x: x, num_iters=1000, lr=1e-2, name="adam", verbose=True
):
    """
    Minimizes a function using an optimizer.

    Parameters:
    -----------
    f: Callable
        The function to be minimized.
    x0: Any
        The initial value of the parameters.
    proj: Callable
        The projection function. Default is the identity function.
    num_iters: int
        The number of iterations. Default is 1000.
    lr: float
        The learning rate. Default is 1e-2.
    name: str
        The name of the optimizer. Default is "adam".
    verbose: bool
        Whether to print the loss at each iteration. Default is True.

    Returns:
    --------
    Any
        The optimized parameters.
    """
    # Define the gradient function
    val_grad_f = jax.value_and_grad(f)

    # Define the optimizer
    opt_update, opt_state = init_optimiser(lr, x0, name)

    # Define the update function
    @jax.jit
    def update(x, opt_state):
        loss, grads = val_grad_f(x)
        updates, new_state = opt_update(grads, opt_state, x)
        new_x = optax.apply_updates(x, updates)
        new_x = proj(new_x)
        return new_x, new_state

    # Minimize the function
    x = x0
    for i in range(num_iters):
        if verbose:
            if i % 100 == 0:
                print(f"Iteration {i}, loss {f(x)}")
        (loss, x), opt_state = update(x, opt_state)

    return (loss, x)


def maximize(
    f, x0, proj=lambda x: x, num_iters=1000, lr=1e-2, name="adam", verbose=True
):
    """
    Maximizes a function using an optimizer.

    Parameters:
    -----------
    f: Callable
        The function to be maximized.
    x0: Any
        The initial value of the parameters.
    proj: Callable
        The projection function. Default is the identity function.
    num_iters: int
        The number of iterations. Default is 1000.
    lr: float
        The learning rate. Default is 1e-2.
    name: str
        The name of the optimizer. Default is "adam".
    verbose: bool
        Whether to print the loss at each iteration. Default is True.

    Returns:
    --------
    Any
        The optimized parameters.
    """
    return minimize(
        lambda x: -f(x),
        x0,
        proj=lambda x: x,
        num_iters=1000,
        lr=1e-2,
        name="adam",
        verbose=verbose,
    )


class LinearLayer(hk.Module):
    """A linear layer class.

    Attributes:
      num_nodes: number of nodes
      activation: activation function
    """

    def __init__(self, num_nodes, activation=lambda x: x):
        super().__init__()
        self.num_nodes = num_nodes
        self.activation = activation

    def __call__(self, x):
        """Applies the linear layer to the input.

        Args:
          x: input tensor

        Returns:
          The output tensor after applying the linear layer.
        """
        x = hk.Linear(self.num_nodes)(x)
        x = self.activation(x)
        return x


class ResidualBlock(hk.Module):
    """A residual block class.

    Attributes:
      num_nodes: number of nodes in the linear layers
      activation: activation function
    """

    def __init__(self, num_nodes, activation=lambda x: x):
        super().__init__()
        self.num_nodes = num_nodes
        self.activation = activation

    def __call__(self, x):
        """Applies the residual block to the input.

        Args:
          x: input tensor

        Returns:
          The output tensor after applying the residual block.
        """
        h = LinearLayer(self.num_nodes, self.activation)(x)
        h = LinearLayer(self.num_nodes)(h)
        return self.activation(h + x, axis=-1)


class BatchNormLinearLayer(hk.Module):
    """A batch norm linear layer class.

    Attributes:
      layer1: a type of layer, e.g., linear
      batch_norm: batch norm layer
      activation: activation function
    """

    def __init__(self, num_nodes, activation):
        super().__init__()
        self.layer1 = hk.Linear(num_nodes)
        self.batch_norm = hk.BatchNorm(False, False, 0.9)
        self.activation = activation

    def __call__(self, x, is_training):
        """Applies the batch norm linear layer to the input.

        Args:
          x: input tensor
          is_training: boolean indicating whether the model is training or not

        Returns:
          The output tensor after applying the batch norm linear layer.
        """
        x = self.layer1(x)
        x = self.batch_norm(x, is_training)
        x = self.activation(x)
        return x


class MyMLP(hk.Module):
    """A multi-layer perceptron class.

    Attributes:
      layers: list of layers
      are_batch_norm: list of booleans indicating whether each layer has batch norm or not
    """

    def __init__(self, num_nodes: list, activations: list, are_batch_norm: list):
        super().__init__()
        self.layers = []
        self.are_batch_norm = are_batch_norm

        for num_node, activation, is_batch_norm in zip(
            num_nodes, activations, are_batch_norm
        ):
            if is_batch_norm:
                self.layers.append(BatchNormLinearLayer(num_node, activation))
            else:
                self.layers.append(LinearLayer(num_node, activation))

    def __call__(self, x, is_training):
        """Applies the multi-layer perceptron to the input.

        Args:
          x: input tensor
          is_training: boolean indicating whether the model is training or not

        Returns:
          The output tensor after applying the multi-layer perceptron.
        """
        for layer, is_batch_norm in zip(self.layers, self.are_batch_norm):
            if is_batch_norm:
                x = layer(x, is_training)
            else:
                x = layer(x)
        return x

# ===== CELL 10 =====
# Set Pylance to ignore jnp.ndarray errors
# pyright: reportPrivateImportUsage = none



@struct.dataclass
class UtilityFunction:
    """A class that stores a utility function for one or multiple consumers with the same utility function consumer_type.
    Attributes:
        utility_type: A string that specifies the type of utility function.
    """

    utility_type: str = struct.field(pytree_node=False)

    def __call__(self, consumption: jnp.ndarray, consumer_type: Dict) -> jnp.ndarray:
        """Applies the utility function to an consumption and a valuation.
        Args:
            consumption: A jnp.ndarray of shape (num_agents, num_commods) representing the consumption.
            consumer_type: A dictionary of parameters for the utility function.
        """

        def get_ces_utility(consumption, valuation, rho):
            # Returns utility value for CES agent
            rho = rho.reshape(-1, 1)
            return jnp.sum(jnp.power(jnp.power(consumption, rho) * valuation, (1/rho)), axis = 1).clip(ZERO_CLIP_MIN)

        # Linear utility function: Perfect Substitutes
        def get_linear_utility(consumption, valuation):
            return jnp.sum(consumption*valuation, axis = 1).clip(ZERO_CLIP_MIN)

        # Cobb-Douglas utility function
        def get_CD_utility(consumption, valuation):
            # For ease of calculation, normalize valautions
            # This does not change the preference relation that the utility function represents
            normalized_vals = valuation / jnp.sum(valuation, keepdims=True)
            util = jnp.prod(jnp.power(consumption, normalized_vals), axis = 1).clip(ZERO_CLIP_MIN)
            # print(util)
            return util

        # Leontief utility function: Perfect Complements
        def get_leontief_utility(consumption, valuation):
            return jnp.min(consumption / valuation, axis = 1).clip(ZERO_CLIP_MIN)

        get_utils = {"CES": get_ces_utility, "linear": get_linear_utility, "Cobb-Douglas": get_CD_utility, "Leontief": get_leontief_utility}


        return get_utils[self.utility_type](consumption, **consumer_type)

@struct.dataclass
class SpotMarket:
    """A class that stores the state of the spot market."""
    consumer_endow: jnp.ndarray
    consumer_type: Dict


@struct.dataclass
class State:
    world_state: jnp.ndarray
    spot_market: SpotMarket

    def replace_state(self, new_world_state, **new_spot_market_params):

        new_spot_market = self.spot_market.replace(**new_spot_market_params) # type: ignore
        new_state = self.replace(world_state = new_world_state, spot_market = new_spot_market) # type: ignore

        return new_state


    def replace_world_state(self, new_world_state):

        new_state = self.replace(world_state = new_world_state) # type: ignore

        return new_state

    def replace_spot_market(self, **new_spot_market_params):

        new_spot_market = self.spot_market.replace(new_spot_market_params) # type: ignore
        new_state = self.replace(spot_market = new_spot_market) # type: ignore

        return new_state


@struct.dataclass
class MarkovEconomy:
    """A class that stores the parameters of a Markov Economy.
    Attributes:
        num_consumers: An integer representing the number of consumers in the economy.
        num_commods: An integer representing the number of goods in the economy.
        num_assets: An integer representing the number of assets in the economy.
        num_world_states: An integer representing the number of world states in the economy.
        util: A utility function for the consumers in the economy.
        asset_return_list: A jnp.ndarray representing the returns of the assets in each world state.
        transition_function: A function that takes the current state, consumption and portfolio and returns the next state.
        discount: A float representing the discount factor.
        init_state_function: A function that returns the initial state of the economy.
        random_seq : An iterator of JAX random keys.
    """
    num_consumers: int = struct.field(pytree_node=False)
    num_commods: int = struct.field(pytree_node=False)
    num_assets: int = struct.field(pytree_node=False)
    num_world_states: int = struct.field(pytree_node=False)
    util: UtilityFunction = struct.field(pytree_node=False)
    asset_return: jnp.ndarray
    transition_function: Callable[["MarkovEconomy", State, jnp.ndarray, jnp.ndarray], State] = struct.field(pytree_node=False)
    discount: float = struct.field(pytree_node=False)
    init_state_function: Callable[["MarkovEconomy"], State] = struct.field(pytree_node=False)
    consumer_endow_range: Tuple[float, float] = struct.field(pytree_node=False)
    consumer_type_range: Tuple[float, float] = struct.field(pytree_node=False)
    asset_return_range: Tuple[float, float] = struct.field(pytree_node=False)
    commod_price_space_sum: float = struct.field(pytree_node=False)
    asset_price_range: Tuple[float, float] = struct.field(pytree_node=False)
    portfolio_range: Tuple[float, float] = struct.field(pytree_node=False)
    commod_price_sum_space: float = struct.field(pytree_node=False)
    # random_seq: hk.PRNGSequence = struct.field(pytree_node=False)




    def get_next_state(self, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> State:
        new_state = self.transition_function(self, state, consumption, portfolio, key)

        # Observe new world state and spot market
        new_world_state = new_state.world_state
        new_spot_market = new_state.spot_market

        # Calculate asset payouts
        asset_payout = portfolio @ self.asset_return[new_world_state]

        # Update Spot Market State
        new_consendow = new_spot_market.consumer_endow + asset_payout
        growth_factor = 50.0  # or 100.0; tune
        max_safe = growth_factor * self.consumer_endow_range[1]

        new_consendow = jnp.clip(new_consendow, a_min=1e-4, a_max=max_safe)
        new_types = new_spot_market.consumer_type


        next_state = state.replace_state(new_world_state, consumer_endow = new_consendow, consumer_type = new_types)

        return next_state

    def get_initial_state(self, key: jax.random.PRNGKey) -> State:
        return self.init_state_function(self, key)

@struct.dataclass
class Policy:
    """A class that stores network and parameters for a policy, and applies the policy to a state.
    Attributes:
        network: A Haiku network.
        params: The parameters of the network.
    """

    network: hk.Transformed = struct.field(pytree_node=False)
    params: hk.Params

    def __call__(self, state: State, *args) -> jnp.ndarray:
        """Applies the policy to a state.
        Args:
            state: A state of the economy.
        Returns:
            The output of the network for the given state.
        """
        return self.network.apply(self.params, state, *args)

@struct.dataclass
class Episode:
    """A trajectory storage.
    Attributes:
        states: States of the trajectory
        actions: Actions of the trajectory
        rewards: Rewards of the trajectory
    """

    state: State
    commod_price: jnp.ndarray
    asset_price: jnp.ndarray
    consumption: jnp.ndarray
    portfolio: jnp.ndarray
    rewards: jnp.ndarray = struct.field(default_factory=jnp.ndarray)

    def get_transition(self, t):
        """Gets the SA(B)R tuple at time t.
        Args:
            t: The time step.
        Returns:
            The transition at time t.
        """
        return jax.tree_util.tree_map(lambda x: x[t], self)


# ===== CELL 12 =====
# Set Pylance to ignore jnp.ndarray errors
# pyright: reportPrivateImportUsage = none

class EconomySimulator:


    @staticmethod
    @functools.partial(jax.jit, static_argnames=["num_samples"])
    def sample_state(economy: MarkovEconomy, num_samples):
        num_world_states = economy.num_world_states
        num_commods = economy.num_commods
        num_assets = economy.num_assets
        num_consumers = economy.num_consumers
        consendow_range = economy.consumer_endow_range
        type_endow_range = economy.consumer_type_range

        world_states_samples = jax.random.randint(jax.random.PRNGKey(SEED), shape = (num_samples,), minval = 0, maxval = num_world_states)
        consumer_endow_samples = jax.random.uniform(jax.random.PRNGKey(SEED), shape = (num_samples, num_consumers, num_commods), minval = consendow_range[0], maxval = consendow_range[1])
        consumer_type_samples = jax.random.uniform(jax.random.PRNGKey(SEED), shape = (num_samples, num_consumers, num_commods), minval = type_endow_range[0], maxval = type_endow_range[1])
        state_samples = jax.vmap(lambda o, e, t: State(o, SpotMarket(e, {"valuation": t})), in_axes = 0)(world_states_samples, consumer_endow_samples, consumer_type_samples)
        # state_samples = [State(o, SpotMarket(e, t)) for (o, e, t) in zip(world_states_samples, consumer_endow_samples, consumer_type_samples)]
        return state_samples


    @staticmethod
    @functools.partial(jax.jit, static_argnames=["num_samples"])
    def sample_init_state(economy: MarkovEconomy, num_samples, key: jax.random.PRNGKey):
        keys = jax.random.split(key, num_samples)
        init_state_samples = jax.vmap(economy.get_initial_state)(keys)
        return init_state_samples

    @staticmethod
    @jax.jit
    def get_consumer_rewards(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio:jnp.ndarray, commod_price: jnp.ndarray, asset_price: jnp.ndarray) -> jnp.ndarray:
        """A function that takes the consumption and returns the rewards of the consumers.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of the assets.

        Returns:
            The rewards of the consumers.
        """
        spot_market = state.spot_market
        consumer_type = spot_market.consumer_type

        # --- Subsistence endowment penalty ---
        # Endowment per good is typically in [0.01, 0.1].
        # We set a "subsistence" target somewhat above the hard floor.
        min_endowment = 2e-3          # tune: 2e-3 or 5e-3 is a nice starting point
        penalty_strength = 10.0        # tune: same order as typical utility
        endow = spot_market.consumer_endow  # (num_consumers, num_commods
        # Relative shortfall per good (0 if above threshold, positive if below).
        rel_shortfall_each = jnp.clip(
            (min_endowment - endow) / (min_endowment + 1e-8),
            a_min=0.0
        )  # shape: (num_consumers, num_commods)
        # Average fractional shortfall across goods: in [0, ∞), but usually [0,1]
        rel_shortfall = jnp.mean(rel_shortfall_each, axis=1)  # (num_consumers,)

        # Quadratic penalty: 0 if at/above subsistence, grows if many goods are below
        penalty = penalty_strength * (rel_shortfall ** 2)

        # return economy.util(consumption, consumer_type) - penalty
        return economy.util(consumption, consumer_type)


    @staticmethod
    @jax.jit
    def get_seller_reward(state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray) -> jnp.ndarray:
        """ A function that takes the commodity and asset prices and returns the reward of the seller.
        Args:
            economy: A MarkovEconomy object.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of the assets.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.

        Returns:
            The reward of the seller.
        """

        spot_market = state.spot_market
        consumer_endow = spot_market.consumer_endow

        excess_commod_demand = jnp.sum(consumption, axis = 0) - jnp.sum(consumer_endow, axis = 0)
        excess_asset_demand = jnp.sum(portfolio, axis = 0)

        return commod_price.T @ excess_commod_demand  + asset_price.T @ excess_asset_demand



    @staticmethod
    @jax.jit
    def get_rewards(economy: MarkovEconomy, state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray) -> jnp.ndarray:
        """A function that takes the current state, consumption and portfolio and returns the rewards.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.

            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.

        Returns:
            The rewards of the of the consumers and seller.
        """

        consumer_rewards = EconomySimulator.get_consumer_rewards(economy, state, consumption, portfolio, commod_price, asset_price)
        seller_reward = EconomySimulator.get_seller_reward(state, commod_price, asset_price, consumption, portfolio)
        rewards = jnp.concatenate([consumer_rewards, seller_reward[..., jnp.newaxis]], axis = 0)

        return rewards

    @staticmethod
    @jax.jit
    def step(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> State:
        """A function that takes the current state, consumption and portfolio and returns the next state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.

        Returns:
            The next state of the economy.
        """

        next_state = economy.get_next_state(state, consumption, portfolio, key)

        return next_state


    @staticmethod
    @jax.jit
    def get_rewards_and_step(economy: MarkovEconomy, state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> Tuple[jnp.ndarray, State]:
        """A function that takes the current state, consumption and portfolio and returns the rewards and next state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of each commodity.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of each asset.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.

        Returns:
            The rewards of the of the consumers and seller and the next state of the economy.
        """
        rewards = EconomySimulator.get_rewards(economy, state, commod_price, asset_price, consumption, portfolio)
        next_state = EconomySimulator.step(economy, state, consumption, portfolio, key)

        return (rewards, next_state)


    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_episodes"])
    def sample_state_value(economy: MarkovEconomy, state: State, policy_profile, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        discount = economy.discount
        init_cumul_rewards = jnp.repeat(0.0, repeats = economy.num_consumers + 1)
        init_val  = (init_cumul_rewards, state, key)

        @jax.jit
        def episode_step(episode_num, episode_state):
            cumul_rewards, state, key = episode_state
            key, subkey = jax.random.split(key) # Split the key for this step
            commod_price, asset_price, consumption, portfolio = policy_profile(state)
            reward, next_state = EconomySimulator.get_rewards_and_step(economy, state, commod_price, asset_price, consumption, portfolio, subkey)
            cumul_rewards += (discount**episode_num)*reward

            return (cumul_rewards, next_state, key)

        cumul_rewards, state, key = jax.lax.fori_loop(0, num_episodes, episode_step, init_val)

        return cumul_rewards

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_episodes"])
    def sample_trajectory(economy: MarkovEconomy, policy_profile, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        # discount = economy.discount # Not used in this function, can be removed
        init_state = economy.get_initial_state(key)

        @jax.jit
        def episode_step(carry, _): # _ is the placeholder for x (unused input)
            state, key = carry
            key, subkey = jax.random.split(key) # Split the key for this step and the next
            commod_price, asset_price, consumption, portfolio = policy_profile(state)
            next_state = EconomySimulator.step(economy, state, consumption, portfolio, subkey) # Use subkey for the step function

            # Return next state and transition
            # Ensure rewards field is explicitly initialized to avoid TypeError with empty jnp.ndarray()
            rewards_placeholder = jnp.zeros(economy.num_consumers + 1) # Shape based on get_rewards output
            episode = Episode(state, commod_price, asset_price, consumption, portfolio, rewards=rewards_placeholder)
            return (next_state, key), episode # Return updated carry and output

        # Get trajectory
        final_carry, trajectory = jax.lax.scan(episode_step, (init_state, key), None, length = num_episodes)

        return trajectory

    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_episodes"])
    def sample_trajectory_and_payoff(economy: MarkovEconomy, policy_profile, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        discount = economy.discount
        init_state = economy.get_initial_state(key)

        @jax.jit
        def episode_step(episode_num, episode_state):
            key, subkey = jax.random.split(key) # Split the key for this step
            cumul_rewards, trajectory, state = episode_state
            commod_price, asset_price, consumption, portfolio = policy_profile(state)
            reward, next_state = EconomySimulator.get_rewards_and_step(economy, state, commod_price, asset_price, consumption, portfolio, subkey)
            cumul_rewards += (discount**episode_num)*reward
            # trajectory += Episode(state, commod_price, asset_price, consumption, portfolio, reward) # This line looks problematic with += on non-mutable objects
            # Assuming 'trajectory' is intended to be accumulated, it would require a different approach or if it's not being used for accumulating, then this line might be a bug.
            # Given the return type of `jnp.ndarray` and `jax.lax.fori_loop` often accumulates scalar values, this might be a placeholder.
            # If the goal is to return the full trajectory of Episodes, `jax.lax.scan` is more appropriate.
            # For now, I'll assume `cumul_rewards` is the primary return of interest for `sample_trajectory_and_payoff`.

            return (cumul_rewards, trajectory, next_state)

        # Initialize an empty trajectory (e.g., list or jax.tree_util.tree_map with appropriate zeros) if it's meant to be accumulated.
        # Since 'Episode' is a struct.dataclass, simply appending to a list won't work in JAX.
        # If trajectory is just a placeholder, the initial empty list `[]` is fine for now, but will likely cause issues if actually used.
        # For simplicity, assuming this function primarily returns cumul_rewards.
        cumul_rewards, _, state = jax.lax.fori_loop(0, num_episodes, episode_step, (jnp.repeat(0.0, repeats = economy.num_consumers + 1), [], init_state))

        return cumul_rewards

    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_samples", "num_episodes"])
    def estimate_state_value(economy: MarkovEconomy, state: State, policy_profile, num_samples: int, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        """Returns an estimate of the state value function from a batch of state value samples at a given state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            policy_profile: A function that takes a state and returns the policy.
            num_samples: An integer representing the number of samples of state value samples to draw.
            num_episodes: An integer representing the number of episodes to sample.
        Returns:
            An estimate of the state value function at the given state.
        """
        # num_samples_list = jnp.arange(num_samples)
        keys = jax.random.split(key, num_samples)
        enumerated_sample_state_value = lambda key: EconomySimulator.sample_state_value(economy, state, policy_profile, num_episodes, key)
        state_value_estimate = jnp.mean(jax.vmap(enumerated_sample_state_value)(keys), axis = 0)

        return state_value_estimate


    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_episodes"])
    def sample_expected_future_value(economy: MarkovEconomy, state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray, policy_profile, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        key, subkey = jax.random.split(key) # Split key for step and sample_state_value
        next_state = EconomySimulator.step(economy, state, consumption, portfolio, subkey)
        state_value_sample = EconomySimulator.sample_state_value(economy, next_state, policy_profile, num_episodes, key)

        return state_value_sample

    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_samples", "num_episodes"])
    def estimate_expected_future_value(economy: MarkovEconomy, state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray, policy_profile, num_samples: int, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        """Returns an estimate of the expected future value function from a batch of expected future value samples at a given state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of the assets.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.
            policy_profile: A function that takes a state and returns the policy.
            num_samples: An integer representing the number of samples of expected future value samples to take.
            num_episodes: An integer representing the number of episodes to sample.
        Returns:
            An estimate of the expected future value function at the given state.
        """
        # num_samples_list = jnp.arange(num_samples)
        keys = jax.random.split(key, num_samples)
        enumerated_sample_state_value = lambda key: EconomySimulator.sample_expected_future_value(economy, state, commod_price, asset_price, consumption, portfolio, policy_profile, num_episodes, key)
        state_value_estimate = jnp.mean(jax.vmap(enumerated_sample_state_value)(keys), axis = 0)

        return state_value_estimate


    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_episodes"])
    def sample_action_value(economy: MarkovEconomy, state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray, policy_profile, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        """Returns a sample of the action value function at a given state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of the assets.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.
            policy_profile: A function that takes a state and returns the policy.
            num_episodes: An integer representing the number of episodes to sample.
        Returns:
            A sample of the action value function at the given state.
        """
        discount = economy.discount
        key1, key2 = jax.random.split(key)
        rewards, next_state = EconomySimulator.get_rewards_and_step(economy, state, commod_price, asset_price, consumption, portfolio, key1)
        state_value_sample = EconomySimulator.sample_state_value(economy, next_state, policy_profile, num_episodes, key2)
        action_value_sample = rewards + discount*state_value_sample

        return action_value_sample

    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_samples", "num_episodes"])
    def estimate_action_value(economy: MarkovEconomy, state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray, policy_profile, num_samples: int, num_episodes: int, key: jax.random.PRNGKey) -> jnp.ndarray:
        """Returns an estimate of the action value function from a batch of action value samples at a given state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of the assets.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.
            policy_profile: A function that takes a state and returns the policy.
            num_samples: An integer representing the number of samples of action value samples to take.
            num_episodes: An integer representing the number of episodes to sample.
        Returns:
            An estimate of the action value function at the given state.
        """
        # num_samples_list = jnp.arange(num_samples)
        keys = jax.random.split(key, num_samples)
        enumerated_sample_action_value = lambda key: EconomySimulator.sample_action_value(economy, state, commod_price, asset_price, consumption, portfolio, policy_profile, num_episodes, key)
        action_value_estimate = jnp.mean(jax.vmap(enumerated_sample_action_value)(keys), axis = 0)

        return action_value_estimate


    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_samples", "num_episodes"])
    def estimate_payoff(economy: MarkovEconomy, policy_profile, num_samples, num_episodes: int, key: jax.random.PRNGKey):
        key1, key2 = jax.random.split(key)
        # init_state_samples = EconomySimulator.sample_state(economy, num_samples)
        init_state_samples = EconomySimulator.sample_init_state(economy, num_samples, key1)

        keys = jax.random.split(key1, num_samples)
        state = economy.get_initial_state(key2)
        enumerated_sample_state_value = lambda k: EconomySimulator.sample_state_value(economy, state, policy_profile, num_episodes, k)
        state_value_sample = jnp.mean(jax.vmap(enumerated_sample_state_value)(keys), axis = 0)

        return state_value_sample

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "br_policy_profile", "num_samples", "num_episodes"])
    def estimate_state_cumulative_regret(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple], br_policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int):
        num_consumers = economy.num_consumers

        consumers_br_seller_policy_profile = lambda s: policy_profile(s)[:2] + br_policy_profile(s)[2:]
        seller_br_consumers_policy_profile = lambda s: br_policy_profile(s)[:2] +  policy_profile(s)[2:]

        consumers_br_payoff = EconomySimulator.estimate_state_value(economy, state, consumers_br_seller_policy_profile, num_samples, num_episodes)[:num_consumers]
        sellers_br_payoff = EconomySimulator.estimate_state_value(economy, state, seller_br_consumers_policy_profile, num_samples, num_episodes)[num_consumers:]

        payoff = EconomySimulator.estimate_state_value(economy, state, policy_profile, num_samples, num_episodes)
        consumers_payoff = payoff[:num_consumers]
        sellers_payoff = payoff[num_consumers:]

        consumers_cumul_regret = jnp.sum(consumers_br_payoff - consumers_payoff).squeeze()
        seller_cumul_regret = (sellers_br_payoff - sellers_payoff).squeeze()

        return consumers_cumul_regret + seller_cumul_regret

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "br_policy_profile", "num_samples", "num_episodes"])
    def estimate_cumulative_regret(economy: MarkovEconomy, policy_profile: Callable[[State], Tuple], br_policy_profile: Callable[[State], Tuple], num_samples:int, num_episodes: int, key: jax.random.PRNGKey):
        key1, key2, key3 = jax.random.split(key, 3)
        num_consumers = economy.num_consumers

        consumers_br_seller_policy_profile = lambda s: policy_profile(s)[:2] + br_policy_profile(s)[2:]
        seller_br_consumers_policy_profile = lambda s: br_policy_profile(s)[:2] +  policy_profile(s)[2:]

        consumers_br_payoff = EconomySimulator.estimate_payoff(economy, consumers_br_seller_policy_profile, num_samples, num_episodes, key1)[:num_consumers]
        sellers_br_payoff = EconomySimulator.estimate_payoff(economy, seller_br_consumers_policy_profile, num_samples, num_episodes, key2)[num_consumers:]

        payoff = EconomySimulator.estimate_payoff(economy, policy_profile, num_samples, num_episodes, key3)

        consumers_payoff = payoff[:num_consumers]
        sellers_payoff = payoff[num_consumers:]

        consumers_cumul_regret = jnp.sum(consumers_br_payoff - consumers_payoff).squeeze()
        seller_cumul_regret = (sellers_br_payoff - sellers_payoff).squeeze()

        return consumers_cumul_regret + seller_cumul_regret

    ############### Market Statistic Functions ##################

    @staticmethod
    @jax.jit
    def get_state_excess_demand(state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """A function that takes the current state, consumption and portfolio and returns the excess demand of the goods and assets.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.
        Returns:
            The excess demand of the goods and assets.
        """
        spot_market = state.spot_market
        consumer_endow = spot_market.consumer_endow
        excess_commod_demand = jnp.sum(consumption, axis = 0) - jnp.sum(consumer_endow, axis = 0)
        excess_asset_demand = jnp.sum(portfolio, axis = 0)

        return (excess_commod_demand, excess_asset_demand)

    @staticmethod
    @jax.jit
    def get_excess_spendings(state: State, commod_price: jnp.ndarray, asset_price: jnp.ndarray, consumption: jnp.ndarray, portfolio: jnp.ndarray) -> jnp.ndarray:
        """A function that takes the current state, consumption and portfolio and returns the excess spending of the consumers.
        Args:
            state: A state of the economy.
            commod_price: A jnp.ndarray of shape (num_commods,) representing the price of the goods.
            asset_price: A jnp.ndarray of shape (num_assets,) representing the price of the assets.
            consumption: A jnp.ndarray of shape (num_consumers, num_commods) representing the consumption of each consumer.
            portfolio: A jnp.ndarray of shape (num_consumers, num_assets) representing the portfolio of each consumer.
        Returns:
            The excess spending of the consumers.
        """
        spot_market = state.spot_market
        consumer_endow = spot_market.consumer_endow

        excess_spendings =  consumer_endow @ commod_price +  portfolio @ asset_price

        return excess_spendings




    # def estimate_state_best_response_and_value(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, solver_params = {}):
    #     """ Estimate the best response commodity prices, asset prices, consumptions, and portfolio to a given policy at a given state.
    #     Args:
    #         economy: A MarkovEconomy object.
    #         state: A state of the economy.
    #         policy_profile: A function that takes a state and returns the policy.
    #         num_samples: An integer representing the number of samples of action value samples to take.
    #         num_episodes: An integer representing the number of episodes to sample.
    #     Returns:
    #         The best responses the given policy and associated best-response state-values at the given state.
    #     """
    #     num_commods = economy.num_commods
    #     num_assets = economy.num_assets
    #     consumer_endow_max = economy.consumer_endow_range[1]
    #     price_space_sum = economy.commod_price_sum_space

    #     commod_price, asset_price, consumption, portfolio = policy_profile(state)

    #     excess_commod_demand, excess_asset_demand = EconomySimulator.get_state_excess_demand(state, consumption, portfolio)

    #     br_commod_price = jax.nn.one_hot(jnp.argmax(excess_commod_demand), num_commods)*price_space_sum
    #     br_asset_price = jnp.clip(excess_asset_demand, a_min= 0.0, a_max = 1.0)*consumer_endow_max

    #     br_seller_state_value = EconomySimulator.estimate_action_value(economy, state, br_commod_price, br_asset_price, consumption, portfolio, policy_profile, num_samples, num_episodes)[-1]

    #     # Get best response consumption and portfolio
    #     br_action_value_function = lambda action: EconomySimulator.estimate_action_value(economy, state, commod_price, asset_price, action[0], action[1], policy_profile, num_samples, num_episodes)

    #     br_consumer_state_value, (br_consumption, br_portfolio) = maximize(br_action_value_function, (consumption, portfolio), proj=lambda x: x)

    #     br_state_value = jnp.concatenate([br_consumer_state_value, br_seller_state_value], axis = 0)

    #     return br_state_value, (br_commod_price, br_asset_price, br_consumption, br_portfolio)

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_samples", "num_episodes"])
    def estimate_state_bellman_error(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        """ Compute the Bellman error of a policy at a given state.
        Args:
            economy: A MarkovEconomy object.
            state: A state of the economy.
            policy_profile: A function that takes a state and returns the policy.
            num_episodes: An integer representing the number of episodes to sample.
        Returns:
            The Bellman error of the policy at the given state.
        """

        key1, key2 = jax.random.split(key)
        policy_state_value = EconomySimulator.estimate_state_value(economy, state, policy_profile, num_samples, num_episodes, key1)

        commod_price, asset_price, consumption, portfolio = policy_profile(state)
        policy_action_value = EconomySimulator.estimate_action_value(economy, state, commod_price, asset_price, consumption, portfolio, policy_profile, num_samples, num_episodes, key2)

        bellman_error = jnp.mean(jnp.square(policy_state_value - policy_action_value))

        return  bellman_error

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_samples", "num_episodes"])
    # def estimate_avg_bellman_error(economy: MarkovEconomy, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
    #     """ Compute the average Bellman error of a policy at any state.
    #     Args:
    #         economy: A MarkovEconomy object.
    #         policy_profile: A function that takes a state and returns the policy.
    #         num_episodes: An integer representing the number of episodes to sample.
    #     Returns:
    #         The avergae Bellman error of the policy at any state.
    #     """
    #     key1, key2 = jax.random.split(key)
    #     # state_samples = EconomySimulator.sample_state(economy, num_samples)
    #     state_samples = EconomySimulator.sample_init_state(economy, num_samples, key1)

    #     enumerated_sample_state_bellman_error = lambda s: EconomySimulator.estimate_state_bellman_error(economy, s, policy_profile, num_samples, num_episodes, key2)
    #     mean_bellman_error = jnp.mean(jax.vmap(enumerated_sample_state_bellman_error)(state_samples), axis = 0)

    #     return mean_bellman_error
    def estimate_avg_bellman_error(economy: MarkovEconomy, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        """ Compute the average Bellman error of a policy at any state.
        Args:
            economy: A MarkovEconomy object.
            policy_profile: A function that takes a state and returns the policy.
            num_episodes: An integer representing the number of episodes to sample.
        Returns:
            The avergae Bellman error of the policy at any state.
        """
        key1, key2 = jax.random.split(key)
        # init_state_samples = EconomySimulator.sample_state(economy, num_samples)
        init_state_samples = EconomySimulator.sample_init_state(economy, num_samples, key1)

        keys = jax.random.split(key1, num_samples)
        # state = economy.get_initial_state(key2) # This was the source of original error because it was used only once.
        # The fix should be to vmap the state as well and provide a unique key for each state sampling
        # I will update init_state_samples to be directly used by vmap
        enumerated_sample_state_bellman_error = lambda s, k: EconomySimulator.estimate_state_bellman_error(economy, s, policy_profile, num_samples, num_episodes, k)
        enumerated_bellman_errors = jax.vmap(enumerated_sample_state_bellman_error)(init_state_samples, keys) # Pass init_state_samples and keys to vmap
        mean_bellman_error = jnp.mean(enumerated_bellman_errors, axis = 0)
        max_bellman_error = jnp.max(enumerated_bellman_errors, axis = 0)

        return mean_bellman_error, max_bellman_error



    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile"])
    def seller_first_order_state_violation(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple]):
        price_space_sum = economy.commod_price_sum_space
        commod_price, asset_price, consumption, portfolio = policy_profile(state)
        excess_commod_demand, excess_asset_demand = EconomySimulator.get_state_excess_demand(state, consumption, portfolio)
        asset_price_feasibility = jnp.sum(asset_price) - price_space_sum
        return jnp.mean(jnp.square(excess_commod_demand)) + jnp.mean(jnp.square(excess_asset_demand))

    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_samples", "num_episodes"])
    def consumers_first_order_state_violation(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        commod_price, asset_price, consumption, portfolio = policy_profile(state)
        consendow = state.spot_market.consumer_endow
        num_consumers = economy.num_consumers
        discount = economy.discount


        util = lambda x: economy.util(x, state.spot_market.consumer_type)
        util_value = util(consumption)
        grad_util_jac = jax.jacfwd(util)(consumption)
        grad_util = jnp.einsum("iij->ij", grad_util_jac)

        consumer_future_value = lambda x, y: EconomySimulator.estimate_expected_future_value(economy, state, commod_price, asset_price, x, y, policy_profile, num_samples, num_episodes, key)[:num_consumers]
        # jac_consumption_state_value = jax.jacfwd(consumer_future_value, argnums = 0)(consumption, portfolio)
        jac_portfolio_state_value = jax.jacfwd(consumer_future_value, argnums = 1)(consumption, portfolio)

        # grad_consumption_state_value = jnp.einsum("iij->ij", jac_consumption_state_value)
        grad_portfolio_state_value = jnp.einsum("iij->ij", jac_portfolio_state_value)

        # bang = util_value + discount*jnp.einsum("ij,ij->i", grad_consumption_state_value, consumption) + discount*jnp.einsum("ij,ij->i", grad_portfolio_state_value, portfolio)
        # bang = util_value + discount*jnp.einsum("ij,ij->i", grad_consumption_state_value, consumption)
        bang = util_value
        # bang_per_buck = bang/(consendow @ commod_price)
        bang_per_buck = bang/(consendow @ commod_price - portfolio @ asset_price)

        # consumption_first_order_violation = grad_util + discount*grad_consumption_state_value - jnp.einsum("i,j->ij", bang_per_buck, commod_price)
        consumption_first_order_violation = grad_util - jnp.einsum("i,j->ij", bang_per_buck, commod_price)
        portfolio_first_order_violation =  discount*grad_portfolio_state_value - jnp.einsum("i,j->ij", bang_per_buck, asset_price)


        consumption_norm = jnp.mean(jnp.square(consumption_first_order_violation))
        portfolio_norm = jnp.mean(jnp.square(portfolio_first_order_violation))

        return consumption_norm + portfolio_norm

    @staticmethod
    @functools.partial(jax.jit, static_argnames=[ "policy_profile", "num_samples", "num_episodes"])
    def first_order_state_violation(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, solver_params={}): # Added solver_params default
        seller_violation = EconomySimulator.seller_first_order_state_violation(economy, state, policy_profile)
        # Fix: need a key for consumers_first_order_state_violation
        key = jax.random.PRNGKey(0) # Temporarily use a fixed key
        consumers_violation = EconomySimulator.consumers_first_order_state_violation(economy, state, policy_profile, num_samples, num_episodes, key)
        return (seller_violation + consumers_violation)/2.0

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_samples", "num_episodes"])
    def estimate_first_order_seller_violation(economy: MarkovEconomy, policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        # state_samples = EconomySimulator.sample_state(economy, num_samples)
        state_samples = EconomySimulator.sample_init_state(economy, num_samples, key)
        violation_samples = jax.vmap(lambda s: EconomySimulator.seller_first_order_state_violation(economy, s, policy_profile) , in_axes = 0)(state_samples)
        violation_estimate = jnp.mean(violation_samples)
        return violation_estimate

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_samples", "num_episodes"])
    def estimate_first_order_consumer_violation(economy: MarkovEconomy,policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        key1, key2 = jax.random.split(key)
        # state_samples = EconomySimulator.sample_state(economy, num_samples)
        state_samples = EconomySimulator.sample_init_state(economy, num_samples, key1)

        keys_for_consumers_violation = jax.random.split(key2, num_samples) # new keys for each vmapped call
        violation_samples = jax.vmap(lambda s, k: EconomySimulator.consumers_first_order_state_violation(economy, s, policy_profile, num_samples, num_episodes, k), in_axes = (0, 0))(state_samples, keys_for_consumers_violation)
        violation_estimate = jnp.mean(violation_samples)
        return violation_estimate


    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "num_samples", "num_episodes"])
    def estimate_first_order_violation(economy: MarkovEconomy,policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        # state_samples = EconomySimulator.sample_state(economy, num_samples)
        state_samples = EconomySimulator.sample_init_state(economy, num_samples, key)
        # Fix: The original code used `solver_params` which was not defined in this scope.
        # Assuming `solver_params` might contain additional parameters for first_order_state_violation,
        # but since it's not defined, I'll remove it from the call for now or pass an empty dict.
        # If `first_order_state_violation` needs a key, it should also be passed.
        # Given the previous fix, first_order_state_violation internally generates a key, so it might not be strictly necessary to pass one externally for this specific call unless `first_order_state_violation` is also refactored to accept an external key.
        # For consistency with other functions accepting a key, adding one here.
        keys_for_violation = jax.random.split(key, num_samples)
        violation_samples = jax.vmap(lambda s, k: EconomySimulator.first_order_state_violation(economy, s, policy_profile, num_samples, num_episodes, solver_params={}, key=k), in_axes = (0, 0))(state_samples, keys_for_violation)
        violation_estimate = jnp.mean(violation_samples)
        return violation_estimate

# ===== CELL 15 =====
network_size = 20
def _eqm_network(state: State, economy: MarkovEconomy):
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    world_state = state.world_state
    asset_return = economy.asset_return[world_state]

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    consumer_endow_min = economy.consumer_endow_range[0]
    consumer_endow_max = economy.consumer_endow_range[1]

    discount = economy.discount

    commod_price_space_sum = economy.commod_price_space_sum
    asset_price_range = economy.asset_price_range
    portfolio_range = economy.portfolio_range

    aggregate_supply = jnp.sum(consumer_endow, axis = 0)

    consumer_type_latent = LinearLayer(network_size, jax.nn.relu)(jnp.concatenate(list(consumer_type.values()), axis = -1))

    consumer_endow_latent = LinearLayer(network_size, jax.nn.relu)(consumer_endow)

    assets_latent_flattened = jnp.concatenate([asset_return, world_state, discount], axis = None)
    consumer_assets_latent = LinearLayer(num_consumers*network_size, jax.nn.relu)(assets_latent_flattened).reshape(num_consumers, network_size)

    consumer_latent = jnp.concatenate([consumer_type_latent, consumer_endow_latent, consumer_assets_latent], axis = -1)
    consumer_latent = LinearLayer(network_size, jax.nn.relu)(consumer_latent)

    price_latent = jnp.sum(consumer_latent, axis = 0)
    price_latent = LinearLayer(network_size, jax.nn.relu)(price_latent)

    commod_price_latent = LinearLayer(network_size, jax.nn.relu)(price_latent)
    commod_price = LinearLayer(num_commods, jax.nn.softmax)(commod_price_latent)*commod_price_space_sum

    asset_price_latent = LinearLayer(network_size, jax.nn.relu)(price_latent)
    asset_price = LinearLayer(num_assets, jax.nn.sigmoid)(asset_price_latent)*asset_price_range[1]

    commod_price_tiled = jnp.tile(commod_price, [num_consumers, 1])
    asset_price_tiled = jnp.tile(asset_price, [num_consumers, 1])

    market_state = jnp.concatenate([consumer_latent, commod_price_tiled, asset_price_tiled], axis = -1)
    market_latent = LinearLayer(network_size, jax.nn.relu)(market_state)

    eps = 1e-8
    # 1) Endowment value in money terms
    #    w_i = sum_j e_ij * p_j
    endow_value = consumer_endow @ commod_price   # (num_consumers,)

    # 2) Raw desired net asset positions (before any constraints)
    y_logits = LinearLayer(num_assets, activation=lambda x: x)(market_latent)
    # Target: at most target_fraction of wealth in absolute asset value (before further scaling)
    target_fraction = 0.5  # tune: 0.1–0.5 is reasonable

    # safe_scale_i ≈ (target_fraction * w_i) / q, so |q * y_i| ≤ target_fraction * w_i
    safe_scale = target_fraction * endow_value / (asset_price + eps)  # (num_consumers,)
    y_raw = jnp.tanh(y_logits) * safe_scale[:, None]

    # Optional global hard bound (keeps things numerically sane)
    y_raw = jnp.clip(y_raw, -portfolio_range[1], portfolio_range[1])

    # 3) First centering: enforce market clearing at the *raw* level
    #    sum_i y_centered_i = 0
    y_centered = y_raw - jnp.mean(y_raw, axis=0, keepdims=True)

    # 4) Leverage control: cap |q * y_i| relative to w_i
    #    asset_value_exposure_i = |q * y_i| gross (long+short)
    asset_value_exposure = jnp.abs(y_centered) @ asset_price  # (num_consumers,)

    max_leverage = 0.2  # <= 0.2× wealth in gross asset value; tune this
    indiv_scale = jnp.where(
        asset_value_exposure > 0.0,
        max_leverage * endow_value / (asset_value_exposure + eps),
        1.0,
    )
    indiv_scale = jnp.clip(indiv_scale, 0.0, 1.0)

    # Scale each agent's position, but this breaks exact zero-sum
    y_scaled = y_centered * indiv_scale[:, None]

    # 5) Second centering: restore exact market clearing after leverage scaling
    #    Now sum_i y_scaled_centered_i = 0 again
    y_scaled_centered = y_scaled - jnp.mean(y_scaled, axis=0, keepdims=True)

    # 6) Goods-budget feasibility: ensure w_i - q * y_i >= 0 for everyone
    asset_value = y_scaled_centered @ asset_price  # (num_consumers,)

    positive = asset_value > 0.0
    alpha_i = jnp.where(
        positive,
        endow_value / (asset_value + eps),   # w_i / (q * y_i)
        1.0
    )
    # Single scalar alpha applied to everyone; preserves zero-sum
    alpha = jnp.clip(jnp.minimum(1.0, jnp.min(alpha_i)), 0.0, 1.0)

    # Final portfolios
    y = alpha * y_scaled_centered  # (num_consumers, num_assets)
    # Check: jnp.sum(portfolio, axis=0) ≈ 0

    # 7) Goods budget and consumption
    goods_budget = endow_value - (y @ asset_price)               # w_i - y_i·q, (num_consumers,)

    goods_logits = LinearLayer(num_commods, activation=lambda x: x)(market_latent)
    goods_shares = jax.nn.softmax(goods_logits, axis=-1)         # (num_consumers, num_commods)

    consumption = goods_shares * (
        goods_budget[:, None] /
        commod_price[None, :].clip(min=ZERO_CLIP_MIN)
    )

    aggregate_supply = jnp.sum(consumer_endow, axis=0)
    consumption = jnp.clip(consumption,
                          a_min=ZERO_CLIP_MIN,
                          a_max=aggregate_supply)

    portfolio = y
    return (commod_price, asset_price, consumption, portfolio)


###########################################################################################################################################################
def _br_network(state: State, action_profile, economy: MarkovEconomy):
    # pi: s=(b, p) -> a' where a' is the budget share matrix
    commod_price, asset_price, consumption, portfolio = action_profile


    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    world_state = state.world_state
    asset_return = economy.asset_return[world_state]

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    consumer_endow_min = economy.consumer_endow_range[0]
    consumer_endow_max = economy.consumer_endow_range[1]

    discount = economy.discount

    commod_price_space_sum = economy.commod_price_space_sum
    asset_price_range = economy.asset_price_range
    portfolio_range = economy.portfolio_range

    consumer_type_latent = LinearLayer(network_size, jax.nn.relu)(jnp.concatenate(list(consumer_type.values()), axis = -1))

    consumer_endow_latent = LinearLayer(network_size, jax.nn.relu)(consumer_endow)

    assets_latent_flattened = jnp.concatenate([asset_return, world_state, discount], axis = None)
    consumer_assets_latent = LinearLayer(num_consumers*network_size, jax.nn.relu)(assets_latent_flattened).reshape(num_consumers, network_size)


    consumer_latent = jnp.concatenate([consumer_type_latent, consumer_endow_latent, consumer_assets_latent], axis = -1)
    consumer_latent = LinearLayer(network_size, jax.nn.relu)(consumer_latent)


    commod_price_tiled = jnp.tile(commod_price, [num_consumers, 1])
    asset_price_tiled = jnp.tile(asset_price, [num_consumers, 1])
    market_state = jnp.concatenate([consumer_latent, commod_price_tiled, asset_price_tiled], axis = -1)
    market_latent = LinearLayer(network_size, jax.nn.relu)(market_state)

    eps = 1e-8
  # 1) Endowment value in money terms
    #    w_i = sum_j e_ij * p_j
    endow_value = consumer_endow @ commod_price   # (num_consumers,)

    # 2) Raw desired net asset positions (before any constraints)
    y_logits = LinearLayer(num_assets, activation=lambda x: x)(market_latent)
    # Target: at most target_fraction of wealth in absolute asset value (before further scaling)
    target_fraction = 0.5  # tune: 0.1–0.5 is reasonable

    # safe_scale_i ≈ (target_fraction * w_i) / q, so |q * y_i| ≤ target_fraction * w_i
    safe_scale = target_fraction * endow_value / (asset_price + eps)  # (num_consumers,)
    y_raw = jnp.tanh(y_logits) * safe_scale[:, None]

    # Optional global hard bound (keeps things numerically sane)
    y_raw = jnp.clip(y_raw, -portfolio_range[1], portfolio_range[1])

    # 3) First centering: enforce market clearing at the *raw* level
    #    sum_i y_centered_i = 0
    y_centered = y_raw - jnp.mean(y_raw, axis=0, keepdims=True)

    # 4) Leverage control: cap |q * y_i| relative to w_i
    #    asset_value_exposure_i = |q * y_i| gross (long+short)
    asset_value_exposure = jnp.abs(y_centered) @ asset_price  # (num_consumers,)

    max_leverage = 0.2  # <= 0.2× wealth in gross asset value; tune this
    indiv_scale = jnp.where(
        asset_value_exposure > 0.0,
        max_leverage * endow_value / (asset_value_exposure + eps),
        1.0,
    )
    indiv_scale = jnp.clip(indiv_scale, 0.0, 1.0)

    # Scale each agent's position, but this breaks exact zero-sum
    y_scaled = y_centered * indiv_scale[:, None]

    # 5) Second centering: restore exact market clearing after leverage scaling
    #    Now sum_i y_scaled_centered_i = 0 again
    y_scaled_centered = y_scaled - jnp.mean(y_scaled, axis=0, keepdims=True)


    # 6) Goods-budget feasibility: ensure w_i - q * y_i >= 0 for everyone
    asset_value = y_scaled_centered @ asset_price  # (num_consumers,)

    positive = asset_value > 0.0
    alpha_i = jnp.where(
        positive,
        endow_value / (asset_value + eps),   # w_i / (q * y_i)
        1.0
    )
    # Single scalar alpha applied to everyone; preserves zero-sum
    alpha = jnp.clip(jnp.minimum(1.0, jnp.min(alpha_i)), 0.0, 1.0)

    # Final portfolios
    y = alpha * y_scaled_centered  # (num_consumers, num_assets)
    # Check: jnp.sum(portfolio, axis=0) ≈ 0

    # 7) Goods budget and consumption
    goods_budget = endow_value - (y @ asset_price)               # w_i - y_i·q, (num_consumers,)

    goods_logits = LinearLayer(num_commods, activation=lambda x: x)(market_latent)
    goods_shares = jax.nn.softmax(goods_logits, axis=-1)         # (num_consumers, num_commods)

    br_consumption = goods_shares * (
        goods_budget[:, None] /
        commod_price[None, :].clip(min=ZERO_CLIP_MIN)
    )

    aggregate_supply = jnp.sum(consumer_endow, axis=0)
    br_consumption = jnp.clip(br_consumption,
                          a_min=ZERO_CLIP_MIN,
                          a_max=aggregate_supply)

    br_portfolio = y




    ######### Best-Response Prices #########
    excess_commod_demand = jnp.sum(consumption, axis = 0) - jnp.sum(consumer_endow, axis = 0)
    excess_asset_demand = jnp.sum(portfolio, axis = 0)

    br_commod_price = jax.nn.softmax(excess_commod_demand)*commod_price_space_sum
    br_asset_price = jax.nn.sigmoid(excess_asset_demand)*asset_price_range[1]

    # br_consumption = jnp.clip(br_consumption, a_min = ZERO_CLIP_MIN)
    # aggregate_supply = jnp.sum(consumer_endow, axis = 0)
    # br_consumption = jnp.clip(consumption, a_min = ZERO_CLIP_MIN, a_max = aggregate_supply)

    return  (br_commod_price, br_asset_price, br_consumption, br_portfolio)

# ===== CELL 17 =====
network_size = 20


def _eqm_network(state: State, economy: MarkovEconomy):
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    world_state = state.world_state
    asset_return = economy.asset_return[world_state]

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    consumer_endow_min = economy.consumer_endow_range[0]
    consumer_endow_max = economy.consumer_endow_range[1]

    discount = economy.discount

    commod_price_space_sum = economy.commod_price_space_sum
    asset_price_range = economy.asset_price_range
    portfolio_range = economy.portfolio_range

    aggregate_supply = jnp.sum(consumer_endow, axis = 0)

    consumer_type_latent = LinearLayer(network_size, jax.nn.relu)(jnp.concatenate(list(consumer_type.values()), axis = -1))

    consumer_endow_latent = LinearLayer(network_size, jax.nn.relu)(consumer_endow)

    assets_latent_flattened = jnp.concatenate([asset_return, world_state, discount], axis = None)
    consumer_assets_latent = LinearLayer(num_consumers*network_size, jax.nn.relu)(assets_latent_flattened).reshape(num_consumers, network_size)

    consumer_latent = jnp.concatenate([consumer_type_latent, consumer_endow_latent, consumer_assets_latent], axis = -1)
    consumer_latent = LinearLayer(network_size, jax.nn.relu)(consumer_latent)

    price_latent = jnp.sum(consumer_latent, axis = 0)
    price_latent = LinearLayer(network_size, jax.nn.relu)(price_latent)

    commod_price_latent = LinearLayer(network_size, jax.nn.relu)(price_latent)
    commod_price = LinearLayer(num_commods, jax.nn.softmax)(commod_price_latent)*commod_price_space_sum

    asset_price_latent = LinearLayer(network_size, jax.nn.relu)(price_latent)
    asset_price = LinearLayer(num_assets, jax.nn.sigmoid)(asset_price_latent)*asset_price_range[1]

    commod_price_tiled = jnp.tile(commod_price, [num_consumers, 1])
    asset_price_tiled = jnp.tile(asset_price, [num_consumers, 1])

    market_state = jnp.concatenate([consumer_latent, commod_price_tiled, asset_price_tiled], axis = -1)

    market_latent = LinearLayer(network_size, jax.nn.relu)(market_state)
    portfolio_sell = LinearLayer(num_assets, jax.nn.sigmoid)(market_latent)*portfolio_range[1]

    budgets = consumer_endow @ commod_price + portfolio_sell @ asset_price

    coefs = LinearLayer(num_commods+num_assets, jax.nn.softmax)(market_latent)

    consumption_coefs = coefs[:, :num_commods]
    portfolio_coefs = coefs[:, num_commods:]
    price_tiled = jnp.tile(jnp.concatenate([commod_price, asset_price]), [num_consumers, 1])

    # Project to budget simplex
    budget_matrix = jnp.tile(budgets, [num_commods+num_assets, 1]).T
    budget_simplices = budget_matrix / price_tiled.clip(min = ZERO_CLIP_MIN)

    budget_simplices_commods = budget_simplices[:, :num_commods]
    budget_simplices_assets = budget_simplices[:, num_commods:]

    consumption = consumption_coefs * budget_simplices_commods
    portfolio_buy = portfolio_coefs * budget_simplices_assets
    portfolio = portfolio_buy - portfolio_sell
    # Make sure portfolio sum up to 0
    portfolio = portfolio - jnp.mean(portfolio, axis = 0)

    aggregate_demand = jnp.sum(consumption, axis = 0)
    # consumption = consumption*jnp.clip(aggregate_supply/(ZERO_CLIP_MIN+aggregate_demand), a_min = ZERO_CLIP_MIN, a_max = 1)
    # consumption = jnp.clip(consumption, a_min = ZERO_CLIP_MIN)
    consumption = jnp.clip(consumption, a_min = ZERO_CLIP_MIN, a_max = aggregate_supply)

    return  (commod_price, asset_price, consumption, portfolio)

##########################################################################################################################################################
def _br_network(state: State, action_profile, economy: MarkovEconomy):
    # pi: s=(b, p) -> a' where a' is the budget share matrix
    commod_price, asset_price, consumption, portfolio = action_profile


    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    world_state = state.world_state
    asset_return = economy.asset_return[world_state]

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    consumer_endow_min = economy.consumer_endow_range[0]
    consumer_endow_max = economy.consumer_endow_range[1]

    discount = economy.discount

    commod_price_space_sum = economy.commod_price_space_sum
    asset_price_range = economy.asset_price_range
    portfolio_range = economy.portfolio_range

    consumer_type_latent = LinearLayer(network_size, jax.nn.relu)(jnp.concatenate(list(consumer_type.values()), axis = -1))

    consumer_endow_latent = LinearLayer(network_size, jax.nn.relu)(consumer_endow)

    assets_latent_flattened = jnp.concatenate([asset_return, world_state, discount], axis = None)
    consumer_assets_latent = LinearLayer(num_consumers*network_size, jax.nn.relu)(assets_latent_flattened).reshape(num_consumers, network_size)


    consumer_latent = jnp.concatenate([consumer_type_latent, consumer_endow_latent, consumer_assets_latent], axis = -1)
    consumer_latent = LinearLayer(network_size, jax.nn.relu)(consumer_latent)


    commod_price_tiled = jnp.tile(commod_price, [num_consumers, 1])
    asset_price_tiled = jnp.tile(asset_price, [num_consumers, 1])
    market_state = jnp.concatenate([consumer_latent, commod_price_tiled, asset_price_tiled], axis = -1)

    market_latent = LinearLayer(network_size, jax.nn.relu)(market_state)
    portfolio_sell = LinearLayer(num_assets, jax.nn.sigmoid)(market_latent)*portfolio_range[1]

    budgets = consumer_endow @ commod_price + portfolio_sell @ asset_price

    coefs = LinearLayer(num_commods+num_assets, jax.nn.softmax)(market_latent)

    consumption_coefs = coefs[:, :num_commods]
    portfolio_coefs = coefs[:, num_commods:]
    price_tiled = jnp.tile(jnp.concatenate([commod_price, asset_price]), [num_consumers, 1])

    # Project to budget simplex
    budget_matrix = jnp.tile(budgets, [num_commods+num_assets, 1]).T
    budget_simplices = budget_matrix / price_tiled.clip(min = ZERO_CLIP_MIN)

    budget_simplices_commods = budget_simplices[:, :num_commods]
    budget_simplices_assets = budget_simplices[:, num_commods:]

    br_consumption = consumption_coefs * budget_simplices_commods
    portfolio_buy = portfolio_coefs * budget_simplices_assets
    br_portfolio = portfolio_buy - portfolio_sell
    # Make sure portfolio sum up to 0
    br_portfolio = br_portfolio - jnp.mean(br_portfolio, axis = 0)


    ######### Best-Response Prices #########
    excess_commod_demand = jnp.sum(consumption, axis = 0) - jnp.sum(consumer_endow, axis = 0)
    excess_asset_demand = jnp.sum(portfolio, axis = 0)

    br_commod_price = jax.nn.softmax(excess_commod_demand)*commod_price_space_sum
    br_asset_price = jax.nn.sigmoid(excess_asset_demand)*asset_price_range[1]

    br_consumption = jnp.clip(br_consumption, a_min = ZERO_CLIP_MIN)
    # aggregate_supply = jnp.sum(consumer_endow, axis = 0)
    # br_consumption = jnp.clip(consumption, a_min = ZERO_CLIP_MIN, a_max = aggregate_supply)

    return  (br_commod_price, br_asset_price, br_consumption, br_portfolio)






# ===== CELL 20 =====
def compute_exploitability(economy: MarkovEconomy, eqm_params: hk.Params, br_network_lr: float, num_epochs: int, num_samples: int, num_episodes:int, print_iter = 1):
    """ Given a eqm network, compute the exploitability of the given eqm policy. """
    cumul_regrets = []
    prng = hk.PRNGSequence(SEED)

    # Initialize eqm network
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))

    # Initialize best-response network
    br_network = hk.without_apply_rng(hk.transform(_br_network))
    br_params = br_network.init(next(prng), economy.get_initial_state(next(prng)), eqm_network.apply(eqm_params, economy.get_initial_state(next(prng)), economy), economy)

    # Initialize Optimizer for best-response network
    br_optimizer, br_opt_state = init_optimiser(br_network_lr, br_params)

    @jax.jit
    def cumulative_neural_loss(eqm_params:  hk.Params, br_params:  hk.Params, key: jax.random.PRNGKey):
        eqm_generator = Policy(eqm_network, eqm_params)
        br_discriminator = Policy(br_network, br_params)

        eqm_policy = lambda s: eqm_generator(s, economy) # type: ignore
        br_policy = lambda s: br_discriminator(s, eqm_generator(s, economy), economy) #type: ignore

        # consumers_br_seller_policy_profile = lambda s: policy_profile(s, economy)[:2] + br_policy_profile(s, policy_profile(s, economy), economy)[2:]
        # seller_br_consumers_policy_profile = lambda s: br_policy_profile(s, policy_profile(s, economy), economy)[:2] +  policy_profile(s, economy)[2:]

        cumul_regret = EconomySimulator.estimate_cumulative_regret(economy, eqm_policy, br_policy, num_samples, num_episodes, key) # type: ignore

        return cumul_regret


    @jax.jit
    def get_grads(eqm_params:  hk.Params, br_params:  hk.Params, key: jax.random.PRNGKey):
        cumul_regret, br_network_grad = jax.value_and_grad(cumulative_neural_loss, argnums=1)(eqm_params, br_params, key)
        return cumul_regret, br_network_grad

    @jax.jit
    def update_params(eqm_params, br_params, br_opt_state, key: jax.random.PRNGKey):
        cumul_regret, br_network_grad = get_grads(eqm_params, br_params, key)

        # Br Network Update
        br_network_grad = jax.tree_util.tree_map(lambda x: -x, br_network_grad)
        br_updates, br_opt_state = br_optimizer(br_network_grad, br_opt_state, br_params)
        br_params = optax.apply_updates(br_params, br_updates)

        return cumul_regret, br_params, br_opt_state

    for epoch in range(num_epochs):

        if epoch % print_iter == 0:
            print(f"==================== Epoch {epoch} ====================")

            cumul_regret = cumulative_neural_loss(eqm_params, br_params, next(prng))
            print(f"Cumulative Regret: {cumul_regret}")
            cumul_regrets.append(cumul_regret)

        cumul_regret, br_params, br_opt_state = update_params(eqm_params, br_params, br_opt_state, next(prng))

    br_policy = Policy(br_network, br_params)

    return cumul_regrets, br_policy

# ===== CELL 22 =====
def exploitability_minimization(economy: MarkovEconomy, eqm_network_lr: float, br_network_lr: float, exp_lr: float, num_epochs: int, num_epochs_exp: int, num_samples: int, num_episodes:int, print_iter = 1, compute_exploit = False):
    """ Training Procedure. """
    cumul_regrets = []
    avg_excess_demands = []
    consumer_first_order_violations = []
    total_first_order_violations = []
    avg_bellman_errors = []
    max_bellman_errors = []
    exploitabilities = []
    eqm_params_hist = []
    prng = hk.PRNGSequence(SEED)

    # Initialize eqm network
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)


    # Initialize Optimizer for eqm network
    fast_eqm_network_lr = eqm_network_lr * 10
    fast_eqm_optimizer, fast_eqm_opt_state = init_optimiser(fast_eqm_network_lr, eqm_params)
    eqm_optimizer, eqm_opt_state = init_optimiser(eqm_network_lr, eqm_params)


    # Initialize best-response network
    br_network = hk.without_apply_rng(hk.transform(_br_network))
    br_params = br_network.init(next(prng), economy.get_initial_state(next(prng)), eqm_network.apply(
                eqm_params, economy.get_initial_state(next(prng)), economy), economy)


    # Initialize Optimizer for best-response network
    fast_br_network_lr = br_network_lr * 10
    fast_br_optimizer, fast_br_opt_state = init_optimiser(fast_br_network_lr, br_params)
    br_optimizer, br_opt_state = init_optimiser(br_network_lr, br_params)


    @jax.jit
    def cumulative_neural_loss(eqm_params:  hk.Params, br_params:  hk.Params, key: jax.random.PRNGKey):
        eqm_generator = Policy(eqm_network, eqm_params)
        br_discriminator = Policy(br_network, br_params)

        eqm_policy = lambda s: eqm_generator(s, economy) # type: ignore
        # br_policy = lambda s: br_discriminator(s, jax.lax.stop_gradient(eqm_generator(s, economy)), economy) #type: ignore
        br_policy = lambda s: br_discriminator(s, eqm_generator(s, economy), economy) #type: ignore


        # consumers_br_seller_policy_profile = lambda s: policy_profile(s, economy)[:2] + br_policy_profile(s, policy_profile(s, economy), economy)[2:]
        # seller_br_consumers_policy_profile = lambda s: br_policy_profile(s, policy_profile(s, economy), economy)[:2] +  policy_profile(s, economy)[2:]

        cumul_regret = EconomySimulator.estimate_cumulative_regret(economy, eqm_policy, br_policy, num_samples, num_episodes, key) # type: ignore

        return cumul_regret


    @jax.jit
    def get_grads(eqm_params:  hk.Params, br_params:  hk.Params, key: jax.random.PRNGKey):
        cumul_regret, (eqm_network_grad, br_network_grad) = jax.value_and_grad(cumulative_neural_loss, argnums=[0, 1])(eqm_params, br_params, key)
        return cumul_regret, eqm_network_grad, br_network_grad

    @jax.jit
    def update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, key: jax.random.PRNGKey):
        cumul_regret, eqm_network_grad, br_network_grad = get_grads(eqm_params, br_params, key)

        # Eqm Network Update
        eqm_updates, eqm_opt_state = eqm_optimizer(eqm_network_grad, eqm_opt_state, eqm_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)

        # Br Network Update
        br_network_grad = jax.tree_util.tree_map(lambda x: -x, br_network_grad)
        br_updates, br_opt_state = br_optimizer(br_network_grad, br_opt_state, br_params)
        br_params = optax.apply_updates(br_params, br_updates)

        return cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state)


    @jax.jit
    def fast_update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, key: jax.random.PRNGKey):
        cumul_regret, eqm_network_grad, br_network_grad = get_grads(eqm_params, br_params, key)

        # Eqm Network Update
        eqm_updates, eqm_opt_state = fast_eqm_optimizer(eqm_network_grad, eqm_opt_state, eqm_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)

        # Br Network Update
        br_network_grad = jax.tree_util.tree_map(lambda x: -x, br_network_grad)
        br_updates, br_opt_state = fast_br_optimizer(br_network_grad, br_opt_state, br_params)
        br_params = optax.apply_updates(br_params, br_updates)

        return cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state)



    state = economy.get_initial_state(jax.random.PRNGKey(SEED))
    for epoch in range(num_epochs):


        if epoch % print_iter == 0:
            print(f"============================================== Epoch {epoch} ==============================================")

            cumul_regret = cumulative_neural_loss(eqm_params, br_params, next(prng))
            eqm_generator = Policy(eqm_network, eqm_params)
            eqm_policy = lambda s: eqm_generator(s, economy)
            excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
            consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
            total_first_order_loss = excess_demand_violation + consumer_first_order_violation #type: ignore
            avg_bellman_error, max_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore

            # commod_price, asset_price, consumption, portfolio = eqm_policy(state)
            # print(f"commod_price: {commod_price}, asset_price: {asset_price}, consumption: {consumption}, portfolio: {portfolio}")
            print(f"Cumulative Regret: {cumul_regret}")
            print(f"Total First Order Violation: {total_first_order_loss}")
            print(f"Average excess demand: {excess_demand_violation}")
            print(f"Consumer first order violation: {consumer_first_order_violation}")
            print(f"Average Bellman Error: {avg_bellman_error}")
            print(f"Max Bellman Error: {max_bellman_error}")


            cumul_regrets.append(cumul_regret)
            total_first_order_violations.append(total_first_order_loss)
            avg_excess_demands.append(excess_demand_violation)
            consumer_first_order_violations.append(consumer_first_order_violation)
            avg_bellman_errors.append(avg_bellman_error)
            max_bellman_errors.append(max_bellman_error)
            eqm_params_hist.append(eqm_params)

            if compute_exploit == True:
              exploits, _ = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, print_iter=print_iter)
              print(f"Exploitabilities: {exploits[-1]}")
              exploitabilities.append(exploits[-1])

        if epoch <  1000:
            cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state) = fast_update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, next(prng))
        else:
            cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state) = update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, next(prng))

    eqm_policy = Policy(eqm_network, eqm_params)
    br_policy = Policy(br_network, br_params)

    return (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors, max_bellman_errors, eqm_params_hist), eqm_policy, br_policy, exploitabilities

# ===== CELL 24 =====
def nested_exploitability_minimization(economy: MarkovEconomy, eqm_network_lr: float, br_network_lr: float, exp_lr: float, num_epochs: int, num_epochs_nested: int, num_epochs_exp: int, num_samples: int, num_episodes:int, print_iter = 1, compute_exploit = False):
    """ Training Procedure. """
    cumul_regrets = []
    avg_excess_demands = []
    consumer_first_order_violations = []
    total_first_order_violations = []
    avg_bellman_errors = []
    exploitabilities = []
    prng = hk.PRNGSequence(SEED)

    # Initialize eqm network
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)


    # Initialize Optimizer for eqm network
    fast_eqm_network_lr = eqm_network_lr * 10
    fast_eqm_optimizer, fast_eqm_opt_state = init_optimiser(fast_eqm_network_lr, eqm_params)
    eqm_optimizer, eqm_opt_state = init_optimiser(eqm_network_lr, eqm_params)


    # Initialize best-response network
    br_network = hk.without_apply_rng(hk.transform(_br_network))
    br_params = br_network.init(next(prng), economy.get_initial_state(next(prng)), eqm_network.apply(
                eqm_params, economy.get_initial_state(next(prng)), economy), economy)


    # Initialize Optimizer for best-response network
    br_optimizer, br_opt_state = init_optimiser(br_network_lr, br_params)


    @jax.jit
    def cumulative_neural_loss(eqm_params:  hk.Params, br_params:  hk.Params, key: jax.random.PRNGKey):
        eqm_generator = Policy(eqm_network, eqm_params)
        br_discriminator = Policy(br_network, br_params)

        eqm_policy = lambda s: eqm_generator(s, economy) # type: ignore
        br_policy = lambda s: br_discriminator(s, eqm_generator(s, economy), economy) #type: ignore

        # consumers_br_seller_policy_profile = lambda s: policy_profile(s, economy)[:2] + br_policy_profile(s, policy_profile(s, economy), economy)[2:]
        # seller_br_consumers_policy_profile = lambda s: br_policy_profile(s, policy_profile(s, economy), economy)[:2] +  policy_profile(s, economy)[2:]

        cumul_regret = EconomySimulator.estimate_cumulative_regret(economy, eqm_policy, br_policy, num_samples, num_episodes, key) # type: ignore

        return cumul_regret


    @jax.jit
    def get_grads(eqm_params:  hk.Params, br_params:  hk.Params, key: jax.random.PRNGKey):
        cumul_regret, (eqm_network_grad, br_network_grad) = jax.value_and_grad(cumulative_neural_loss, argnums=[0, 1])(eqm_params, br_params, key)
        return cumul_regret, eqm_network_grad, br_network_grad

    @jax.jit
    def update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, key: jax.random.PRNGKey):

        # Br Network Update
        for iter in range(num_epochs_nested):
          cumul_regret, eqm_network_grad, br_network_grad = get_grads(eqm_params, br_param, key)
          br_network_grad = jax.tree_util.tree_map(lambda x: -x, br_network_grad)
          br_updates, br_opt_state = br_optimizer(br_network_grad, br_opt_state, br_params)
          br_params = optax.apply_updates(br_params, br_updates)

        # Eqm Network Update
        cumul_regret, eqm_network_grad, br_network_grad = get_grads(eqm_params, br_params, key)
        eqm_updates, eqm_opt_state = eqm_optimizer(eqm_network_grad, eqm_opt_state, eqm_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)


        return cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state)


    @jax.jit
    def fast_update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, key: jax.random.PRNGKey):
        # Br Network Update
        for iter in range(num_epochs_nested):
          cumul_regret, eqm_network_grad, br_network_grad = get_grads(eqm_params, br_params, key)
          br_network_grad = jax.tree_util.tree_map(lambda x: -x, br_network_grad)
          br_updates, br_opt_state = br_optimizer(br_network_grad, br_opt_state, br_params)
          br_params = optax.apply_updates(br_params, br_updates)

        # Eqm Network Update
        cumul_regret, eqm_network_grad, br_network_grad = get_grads(eqm_params, br_params, key)
        eqm_updates, eqm_opt_state = fast_eqm_optimizer(eqm_network_grad, eqm_opt_state, eqm_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)

        return cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state)


    state = economy.get_initial_state(jax.random.PRNGKey(SEED))
    for epoch in range(num_epochs):


        if epoch % print_iter == 0:
            print(f"==================== Epoch {epoch} ====================")

            cumul_regret = cumulative_neural_loss(eqm_params, br_params, next(prng))
            eqm_generator = Policy(eqm_network, eqm_params)
            eqm_policy = lambda s: eqm_generator(s, economy)
            excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
            consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
            total_first_order_loss = excess_demand_violation + consumer_first_order_violation #type: ignore
            avg_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore

            commod_price, asset_price, consumption, portfolio = eqm_policy(state)
            print(f"commod_price: {commod_price}, asset_price: {asset_price}, consumption: {consumption}, portfolio: {portfolio}")
            print(f"Cumulative Regret: {cumul_regret}")
            print(f"Total First Order Violation: {total_first_order_loss}")
            print(f"Average excess demand: {excess_demand_violation}")
            print(f"Consumer first order violation: {consumer_first_order_violation}")
            print(f"Average Bellman Error: {avg_bellman_error}")


            cumul_regrets.append(cumul_regret)
            total_first_order_violations.append(total_first_order_loss)
            avg_excess_demands.append(excess_demand_violation)
            consumer_first_order_violations.append(consumer_first_order_violation)
            avg_bellman_errors.append(avg_bellman_error)

            if compute_exploit == True:
              exploits, _ = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, print_iter=print_iter)
              print(f"Exploitabilities: {exploits[-1]}")
              exploitabilities.append(exploits[-1])

        if epoch <  1000:
            cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state) = fast_update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, next(prng))
        else:
            cumul_regret, (eqm_params, br_params), (eqm_opt_state, br_opt_state) = update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, next(prng))


    eqm_policy = Policy(eqm_network, eqm_params)
    br_policy = Policy(br_network, br_params)

    return (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors), eqm_policy, br_policy, exploitabilities

# ===== CELL 26 =====
def neural_projection_method(economy: MarkovEconomy, eqm_network_lr: float, exp_lr: float, balance_constant: float, num_epochs: int, num_epochs_exp: int, num_samples: int, num_episodes:int, print_iter = 1, compute_exploit = False):
    """ Training Procedure. """

    total_first_order_violations = []
    avg_excess_demands = []
    consumer_first_order_violations = []
    avg_bellman_errors = []
    max_bellman_errors = []
    exploitabilities = []
    num_samples_bell = 100

    prng = hk.PRNGSequence(SEED)

    # Initialize eqm network
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)

    # Ensure we use same key for npm training
    key = next(prng)
    key = next(prng)
    key = next(prng)
    key = next(prng)


    # Initialize Optimizer for eqm network
    eqm_optimizer, eqm_opt_state = init_optimiser(eqm_network_lr, eqm_params)


    @jax.jit
    def neural_loss(eqm_params:  hk.Params, key: jax.random.PRNGKey):
        key1, key2, key3 = jax.random.split(key, 3)
        eqm_generator = Policy(eqm_network, eqm_params)
        eqm_policy = lambda s: eqm_generator(s, economy) # type: ignore
        excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, key1) # type: ignore
        consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, key2) # type: ignore
        first_order_violation = excess_demand_violation + consumer_first_order_violation
        avg_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, key3)[0] # type: ignore

        return balance_constant * first_order_violation + (1 - balance_constant) * avg_bellman_error



    @jax.jit
    def get_grads(eqm_params:  hk.Params, key):
        loss, eqm_network_grad = jax.value_and_grad(neural_loss)(eqm_params, key)
        return loss, eqm_network_grad

    @jax.jit
    def update_params(eqm_params, eqm_opt_state, key):
        loss, eqm_network_grad = get_grads(eqm_params, key)

        # Eqm Network Update
        eqm_updates, eqm_opt_state = eqm_optimizer(eqm_network_grad, eqm_opt_state, eqm_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)

        return loss, eqm_params, eqm_opt_state

    for epoch in range(num_epochs):

        state = economy.get_initial_state(jax.random.PRNGKey(SEED))
        if epoch % print_iter == 0:
            print(f"==================== Epoch {epoch} ====================")

            eqm_generator = Policy(eqm_network, eqm_params)
            eqm_policy = lambda s: eqm_generator(s, economy)
            excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
            consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
            total_first_order_loss = excess_demand_violation + consumer_first_order_violation #type: ignore
            avg_bellman_error, max_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples_bell, num_episodes, next(prng)) # type: ignore

            # commod_price, asset_price, consumption, portfolio = eqm_policy(state)
            # print(f"commod_price: {commod_price}, asset_price: {asset_price}, consumption: {consumption}, portfolio: {portfolio}")
            print(f"Loss: {total_first_order_loss+avg_bellman_error}")
            print(f"Average excess demand: {excess_demand_violation}")
            print(f"Consumer first order violation: {consumer_first_order_violation}")
            print(f"Average Bellman Error: {avg_bellman_error}")
            print(f"Max Bellman Error: {max_bellman_error}")

            total_first_order_violations.append(total_first_order_loss)
            avg_excess_demands.append(excess_demand_violation)
            consumer_first_order_violations.append(consumer_first_order_violation)
            avg_bellman_errors.append(avg_bellman_error)
            max_bellman_errors.append(max_bellman_error)

            if compute_exploit == True:
              exploits, _ = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, print_iter=print_iter)
              print(f"Exploitabilities: {exploits[-1]}")
              exploitabilities.append(exploits[-1])

        _, eqm_params, eqm_opt_state = update_params(eqm_params, eqm_opt_state, next(prng))



    eqm_policy = Policy(eqm_network, eqm_params)

    return (total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors, max_bellman_errors), eqm_policy, exploitabilities

# ===== CELL 28 =====
def plot_loss_dict(losses, print_iter, title = ""):
    num_losses = len(losses)
    num_rows = (num_losses - 1) // 3 + 1
    fig, axs = plt.subplots(num_rows, 3, figsize=(10, 3*num_rows))
    for i, (name, loss) in enumerate(losses.items()):
        row = i // 3
        col = i % 3
        x_axis = np.array(range(0, len(loss)))* print_iter
        if num_rows == 1:
            axs[col].plot(x_axis, loss)
            axs[col].set_title(name)
            continue
        axs[row, col].plot(x_axis, loss)
        axs[row, col].set_title(name)

    fig.suptitle(title, fontsize=16)  # Customize the title and font size
    plt.tight_layout(rect=[0, 0, 1, 1])

    plt.show()

def plot_loss_overlay_dict(losses, print_iter, title = ""):
    num_plots = len(losses)  # Number of subplots needed
    num_cols = 3  # Number of columns per row
    num_rows = (num_plots - 1) // num_cols + 1

    fig, axs = plt.subplots(num_rows, num_cols, figsize=(10, 3 * num_rows))

    # Flatten axs array for easy indexing and handle cases where axs is not an array
    if num_rows * num_cols == 1:
        axs = [axs]
    else:
        axs = axs.flatten()

    # Iterate over the plots and their corresponding data
    for i, (plot_title, curves_dict) in enumerate(losses.items()):
        ax = axs[i]
        for legend_title, loss_values in curves_dict.items():
            x_axis = np.array(range(0, len(loss_values)))* print_iter
            ax.plot(x_axis, loss_values, label=legend_title)
        ax.set_title(plot_title)
        ax.legend()
        ax.set_xlabel("Iterations")  # Default x-axis label
        ax.set_ylabel("Normalized Values")  # Default y-axis label

    # Remove any unused subplots
    for j in range(num_plots, len(axs)):
        fig.delaxes(axs[j])

    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 1])
    plt.show()


def plot_loss_dicts(loss_dicts, print_iter = 50, dict_names=None, title="",
                    row_label_pos="above",   # "above" or "below"
                    label_pad=0.06):         # fraction of that row's height
    """
    Grid: rows = loss keys, cols = dictionaries.
    Row labels are placed using the actual axes positions after layout,
    so they align perfectly with each row.

    label_pad is a fraction of the row height (not the whole figure).
    """
    if not loss_dicts:
        raise ValueError("loss_dicts must be non-empty")

    n = len(loss_dicts)
    if dict_names is None:
        dict_names = [f"Dict {i+1}" for i in range(n)]
    if len(dict_names) != n:
        raise ValueError("dict_names length must match number of dictionaries")

    # common keys, preserving first dict's order
    first_keys = list(loss_dicts[0].keys())
    common_keys = [k for k in first_keys if all(k in d for d in loss_dicts)]
    if not common_keys:
        raise ValueError("No common keys across dictionaries")

    rows, cols = len(common_keys), n
    fig, axs = plt.subplots(rows, cols, figsize=(4.0*cols, 2.3*rows), sharex="col")

    # make axs a (rows, cols) array
    if rows == 1 and cols == 1:
        axs = np.array([[axs]])
    elif rows == 1:
        axs = np.array([axs])
    elif cols == 1:
        axs = np.array([[ax] for ax in axs])

    # plot
    for r, key in enumerate(common_keys):
        for c, (name, dct) in enumerate(zip(dict_names, loss_dicts)):
            ax = axs[r, c]
            y = dct[key]
            # SCALE X BY print_iter SO TICKS SHOW TRUE EPOCHS
            x = np.arange(len(y)) * print_iter
            ax.plot(x, y)
            ax.grid(True, alpha=0.25)
            if r == 0:  # column titles on first row
                ax.set_title(name, fontsize=10)
            if r == rows - 1:
                ax.set_xlabel("epoch")

    if title:
        fig.suptitle(title, fontsize=14, y=0.995)

    # layout first, so axes positions are final
    fig.tight_layout(rect=[0.03, 0.03, 0.97, 0.96])
    fig.canvas.draw()  # ensure positions are updated

    # place a centered label per row using actual axes bounds
    for r in range(rows):
        row_axes = axs[r, :].ravel()
        # bounds in figure coords
        row_left   = min(ax.get_position().x0 for ax in row_axes)
        row_right  = max(ax.get_position().x1 for ax in row_axes)
        row_bottom = min(ax.get_position().y0 for ax in row_axes)
        row_top    = max(ax.get_position().y1 for ax in row_axes)
        row_height = row_top - row_bottom

        x_center = 0.5 * (row_left + row_right)
        if row_label_pos.lower() in ("above", "top"):
            y = row_top + label_pad * row_height
            va = "bottom"
        else:  # "below"
            y = row_bottom - label_pad * row_height
            va = "top"

        # clamp a bit to avoid clipping
        y = max(0.002, min(0.998, y))

        fig.text(x_center, y, common_keys[r],
                 ha="center", va=va, fontsize=11, fontweight="bold",
                 transform=fig.transFigure)

    plt.show()



# ===== CELL 32 =====
# pyright: reportPrivateImportUsage = none

# Market parameters
# key = jax.random.PRNGKey(SEED)


max_supply = 1.0
commod_price_sum_space = 10.0
num_consumers = 7
num_commods = 5
num_assets = 1
num_world_states = 4
util_type = "linear"
discount = 0.9
consumer_endow_range = (0.1*max_supply/(num_consumers), max_supply/(num_consumers))
consumer_type_range = (1.0, 5.0)
asset_return_range = (0.5, 1.1)
asset_price_range = (ZERO_CLIP_MIN, max_supply)
portfolio_range = (-commod_price_sum_space, commod_price_sum_space)


asset_return = jax.random.uniform(key, shape=(num_world_states, num_assets, num_commods), minval = asset_return_range[0], maxval = asset_return_range[1])

world_state_probs = (1/num_world_states)*jnp.ones(num_world_states)
income_rate = jnp.ones(num_consumers*num_commods).reshape(num_consumers, num_commods)/(num_consumers*num_commods)*0.2

@jax.jit
def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray) -> State:
    key, subkey = jax.random.split(jax.random.PRNGKey(SEED))
    world_state = state.world_state

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    # Get next world state
    next_world_state =  0 # jax.random.choice(key, jnp.arange(num_world_states), p = world_state_probs)

    # Get next consumer endowments
    # next_consumer_endow = income_rate #+ jax.random.normal(subkey, shape=(num_consumers, num_commods))
    next_consumer_endow = jnp.ones((num_consumers, num_commods))*consumer_endow_range[0]
    next_consumer_endow = jnp.clip(next_consumer_endow, consumer_endow_range[0], consumer_endow_range[1])

    # Get next consumer types
    next_consumer_type = consumer_type
    next_consumer_type = jax.tree_util.tree_map( lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]), consumer_type)

    return state.replace_state(next_world_state, consumer_endow = next_consumer_endow, consumer_type = next_consumer_type)

@jax.jit
def init_state_function(economy: MarkovEconomy) -> State:
    key, subkey = jax.random.split(jax.random.PRNGKey(SEED))

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    init_world_state = jnp.array(0) # jax.random.choice(key, jnp.arange(num_world_states, dtype = int), p = world_state_probs)

    # Get next consumer endowments
    init_consumer_endow = jax.random.uniform(key, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis = 0, keepdims= True)

    # Get next consumer types
    init_consumer_valuation = jax.random.uniform(key, shape=(num_consumers, num_commods), minval = consumer_type_range[0], maxval = consumer_type_range[1])
    init_consumer_type = {
        "valuation": init_consumer_valuation
    }

    return State(init_world_state, SpotMarket(init_consumer_endow, init_consumer_type))



economy_linear = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, asset_return_range, commod_price_sum_space, asset_price_range, portfolio_range)


# ===== CELL 34 =====
# pyright: reportPrivateImportUsage = none

# Market parameters
key = jax.random.PRNGKey(SEED)

max_supply = 1.0
commod_price_sum_space = 10.0
num_consumers = 10
num_commods = 10
num_assets = 1
num_world_states = 5
util_type = "linear"
discount = 0.9
consumer_endow_range = (0.1*max_supply/(num_consumers), max_supply/(num_consumers))
consumer_type_range = (1.0, 5.0)
asset_return_range = (0.5, 1.1)
asset_price_range = (ZERO_CLIP_MIN, max_supply)
portfolio_range = (-commod_price_sum_space, commod_price_sum_space)


asset_return = jax.random.uniform(key, shape=(num_world_states, num_assets, num_commods), minval = asset_return_range[0], maxval = asset_return_range[1])

world_state_probs = (1/num_world_states)*jnp.ones(num_world_states)
income_rate = jnp.ones(num_consumers*num_commods).reshape(num_consumers, num_commods)/(num_consumers*num_commods)*0.2

@jax.jit
def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> State:
    key, subkey = jax.random.split(key)
    world_state = state.world_state

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    # Get next world state
    # jax.random.choice(key, jnp.arange(num_world_states), p = world_state_probs)
    next_world_state =  0

    # Get next consumer endowments
    # next_consumer_endow = income_rate #+ jax.random.normal(subkey, shape=(num_consumers, num_commods))
    next_consumer_endow = jnp.ones((num_consumers, num_commods))*consumer_endow_range[0]
    next_consumer_endow = jnp.clip(next_consumer_endow, consumer_endow_range[0], consumer_endow_range[1])

    # Get next consumer types
    next_consumer_type = consumer_type
    next_consumer_type = jax.tree_util.tree_map( lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]), consumer_type)

    return state.replace_state(next_world_state, consumer_endow = next_consumer_endow, consumer_type = next_consumer_type)

@jax.jit
def init_state_function(economy: MarkovEconomy, key: jax.random.PRNGKey) -> State:
    # key, subkey = jax.random.split(key)
    key, subkey = jax.random.split(jax.random.PRNGKey(SEED))

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    init_world_state = jnp.array(0) # jax.random.choice(key, jnp.arange(num_world_states, dtype = int), p = world_state_probs)

    # Get next consumer endowments
    init_consumer_endow = jax.random.uniform(key, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis = 0, keepdims= True)

    # Get next consumer types
    init_consumer_valuation = jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_type_range[0], maxval = consumer_type_range[1])
    init_consumer_type = {
        "valuation": init_consumer_valuation
    }

    return State(init_world_state, SpotMarket(init_consumer_endow, init_consumer_type))


economy_linear = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, asset_return_range, commod_price_sum_space, asset_price_range, portfolio_range)


# ===== CELL 37 =====
br_lr_sweep = [6e-5]
num_samples = 1
num_epochs = 1000
num_episodes = 30
print_iter = 100

prng = hk.PRNGSequence(SEED)
eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
eqm_params = eqm_network.init(next(prng), economy_linear.get_initial_state(next(prng)), economy_linear)

data_exp_cumul_regrets_linear = {f"Br lr: {br_lr}": [] for br_lr in br_lr_sweep}
for br_lr in br_lr_sweep:
    print(f"==================== EBr lr: {br_lr} ====================")
    cumul_regrets, br_policy = compute_exploitability(economy_linear, eqm_params, br_lr, num_epochs, num_samples, num_episodes, print_iter=print_iter)
    data_exp_cumul_regrets_linear[f"Br lr: {br_lr}"] = cumul_regrets

# ===== CELL 38 =====
plot_loss_dict(data_exp_cumul_regrets_linear, "Cumulative Regret")

# ===== CELL 40 =====
# Initialize training parameters
eqm_lr_sweep = [1e-5, 1.5e-5, 2e-5]
br_lr_sweep = [1e-5, 1.5e-5, 2e-5]
exp_lr = 1e-4



# eqm_lr_sweep = [1e-5, 1e-6, 1e-7]
# br_lr_sweep = [1e-4, 1e-5, 1e-6]


num_samples = 1
num_epochs = 1000
num_epochs_exp = 800
num_episodes = 30
print_iter = 200

data_cumul_regrets_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_total_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_excess_demand_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_consumer_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_bellman_error_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_exploitabilities_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
    print(f"==================== Eqm. lr: {eqm_lr}, Br lr: {br_lr} ====================")

    (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_error), _, _, exploitabilities = exploitability_minimization(economy_linear, eqm_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=False)


    data_cumul_regrets_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = cumul_regrets
    data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = total_first_order_violations
    data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_bellman_error
    data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = exploitabilities

# ===== CELL 41 =====


# Create the "data" folder if it doesn't exist
data_folder = "data/linear/gap"  # Update the path if needed
os.makedirs(data_folder, exist_ok=True)

# Define the dictionaries to store
data_to_store = {
    "data_cumul_regrets_linear_gap": data_cumul_regrets_linear_gap,
    "data_total_first_order_violations_linear_gap": data_total_first_order_violations_linear_gap,
    "data_avg_excess_demand_linear_gap": data_avg_excess_demand_linear_gap,
    "data_consumer_first_order_violations_linear_gap": data_consumer_first_order_violations_linear_gap,
    "data_avg_bellman_error_linear_gap": data_avg_bellman_error_linear_gap,
    "data_exploitabilities_linear_gap": data_exploitabilities_linear_gap
}


# Save each dictionary to a separate file in the "data" folder
for name, data in data_to_store.items():
    file_path = os.path.join(data_folder, f"{name}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

print("Dictionaries saved to Google Drive.")


# ===== CELL 42 =====
plot_loss_dict(data_cumul_regrets_linear_gap, "Cumulative Regret")
plot_loss_dict(data_total_first_order_violations_linear_gap, "Total First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_gap, " Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_gap, "First-Order Consumer Violation")
plot_loss_dict(data_avg_bellman_error_linear_gap, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_gap, "Exploitabilities")

# ===== CELL 44 =====
# Initialize training parameters
eqm_lr_sweep = [5e-6, 2.5e-6]
br_lr_sweep = [1e-2]
exp_lr = 1e-4



num_samples = 8
num_epochs = 1000
num_epochs_exp = 800
num_epochs_nested = 10
num_episodes = 30
print_iter = 200

data_cumul_regrets_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_total_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_excess_demand_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_consumer_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_bellman_error_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_exploitabilities_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
    print(f"==================== Eqm. lr: {eqm_lr}, Br lr: {br_lr} ====================")

    (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_error), _, _, exploitabilities = nested_exploitability_minimization(economy_linear, eqm_lr, br_lr, exp_lr, num_epochs, num_epochs_nested, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=False)


    data_cumul_regrets_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = cumul_regrets
    data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = total_first_order_violations
    data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_bellman_error
    data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = exploitabilities

# ===== CELL 45 =====


# Create the "data" folder if it doesn't exist
data_folder = "data/linear/gap"  # Update the path if needed
os.makedirs(data_folder, exist_ok=True)

# Define the dictionaries to store
data_to_store = {
    "data_cumul_regrets_linear_gap": data_cumul_regrets_linear_gap,
    "data_total_first_order_violations_linear_gap": data_total_first_order_violations_linear_gap,
    "data_avg_excess_demand_linear_gap": data_avg_excess_demand_linear_gap,
    "data_consumer_first_order_violations_linear_gap": data_consumer_first_order_violations_linear_gap,
    "data_avg_bellman_error_linear_gap": data_avg_bellman_error_linear_gap,
    "data_exploitabilities_linear_gap": data_exploitabilities_linear_gap
}


# Save each dictionary to a separate file in the "data" folder
for name, data in data_to_store.items():
    file_path = os.path.join(data_folder, f"{name}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

print("Dictionaries saved to Google Drive.")


# ===== CELL 46 =====
plot_loss_dict(data_cumul_regrets_linear_gap, "Cumulative Regret")
plot_loss_dict(data_total_first_order_violations_linear_gap, "Total First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_gap, " Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_gap, "First-Order Consumer Violation")
plot_loss_dict(data_avg_bellman_error_linear_gap, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_gap, "Exploitabilities")

# ===== CELL 48 =====
# Initialize training parameters
eqm_lr_sweep = [5e-5, 1e-4]
exp_lr=1e-4
balance_constant_sweep = [0.5]

num_samples = 1
# num_epochs = 1000
num_epochs = 2
num_epochs_exp = 800
num_episodes = 30
print_iter = 200




data_total_first_order_violations_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_avg_excess_demand_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_consumer_first_order_violations_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_avg_bellman_error_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_exploitabilities_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
for eqm_lr, balance_const  in product(eqm_lr_sweep, balance_constant_sweep):
    print(f"==================== Eqm lr: {eqm_lr}, Balance: {balance_const} ====================")

    (total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors), _, exploitabilities = neural_projection_method(economy_linear, eqm_lr, exp_lr, balance_const, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit = False)


    data_total_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = total_first_order_violations
    data_avg_excess_demand_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = avg_bellman_errors
    data_exploitabilities_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = exploitabilities

# ===== CELL 49 =====
plot_loss_dict(data_total_first_order_violations_linear_npm, "First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_npm, "Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_npm, "Consumer First-Order Violation")
plot_loss_dict(data_avg_bellman_error_linear_npm, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_npm, "Exploitabilities")

# ===== CELL 50 =====
# Create the "data" folder if it doesn't exist
data_folder = "data/linear/npm"  # Update the path if needed
os.makedirs(data_folder, exist_ok=True)

# Define the dictionaries to store
data_to_store = {
    "data_total_first_order_violations_linear_npm": data_total_first_order_violations_linear_npm,
    "data_avg_excess_demand_linear_npm": data_avg_excess_demand_linear_npm,
    "data_consumer_first_order_violations_linear_npm": data_consumer_first_order_violations_linear_npm,
    "data_avg_bellman_error_linear_npm": data_avg_bellman_error_linear_npm,
    "data_exploitabilities_linear_npm": data_exploitabilities_linear_npm
}


# Save each dictionary to a separate file in the "data" folder
for name, data in data_to_store.items():
    file_path = os.path.join(data_folder, f"{name}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

print("Dictionaries saved to Google Drive.")


# ===== CELL 51 =====
eqm_lr_sweep = [1e-4, 1e-5, 1e-6, 1e-7]
br_lr_sweep = [1e-4, 1e-5, 1e-6, 1e-7]
eqm_lr_sweep_npm = [5e-5]
data_linear = {}
balance_const = 0.5
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
  for eqm_lr_npm in eqm_lr_sweep_npm:
    data_linear[f"({eqm_lr, br_lr}), {eqm_lr_npm}"] = {
          "Total First Order Violation":       {"GAP": data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"],
                                                     "NPM": data_total_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr_npm}, Balance: {balance_const}"]},
                "Excess Demand Violation":          {"GAP": data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"],
                                                     "NPM": data_avg_excess_demand_linear_npm[f"Eqm lr: {eqm_lr_npm}, Balance: {balance_const}"]},
                "Consumer First-Order Violation":   {"GAP": data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"],
                                                     "NPM": data_consumer_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr_npm}, Balance: {balance_const}"]},
                "Avg Bellman Error":                {"GAP": data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"],
                                                  "NPM": data_avg_bellman_error_linear_npm[f"Eqm lr: {eqm_lr_npm}, Balance: {balance_const}"]},
               "Exploitability":                   {"GAP": data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"],
                                                     "NPM": data_exploitabilities_linear_npm[f"Eqm lr: {eqm_lr_npm}, Balance: {balance_const}"]}

               }

# ===== CELL 52 =====
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
  for eqm_lr_npm in eqm_lr_sweep_npm:
    plot_loss_overlay_dict(data_linear[f"({eqm_lr, br_lr}), {eqm_lr_npm}"], f"Linear Economy ({eqm_lr, br_lr}), {eqm_lr_npm}")

# ===== CELL 54 =====
# Initialize training parameters
num_samples = 1
num_epochs = 2000
num_epochs_exp = 1000
num_episodes = 30
gap_lr = 1e-5
br_lr = 1e-5
npm_lr = 1e-4
exp_lr = 5e-5
balance_constant = 0.5
print_iter = 200

(data_cumul_regrets_linear_gap, data_total_first_order_violations_linear_gap, data_avg_excess_demand_linear_gap, data_consumer_first_order_violations_linear_gap, data_avg_bellman_error_linear_gap), _, _, exploitabilities_gap = exploitability_minimization(economy_linear, gap_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit = True)



(data_total_first_order_violations_linear_npm, data_avg_excess_demand_linear_npm, data_consumer_first_order_violations_linear_npm, data_avg_bellman_error_linear_npm), _, exploitabilities_npm  = neural_projection_method(economy_linear, npm_lr, exp_lr, balance_constant, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=True)


data_linear = {"Total First Order Violation":       {"GAP": data_total_first_order_violations_linear_gap,
                                                     "NPM": data_total_first_order_violations_linear_npm},
                "Excess Demand Violation":          {"GAP": data_avg_excess_demand_linear_gap,
                                                     "NPM": data_avg_excess_demand_linear_npm},
                "Consumer First-Order Violation":   {"GAP": data_consumer_first_order_violations_linear_gap,
                                                     "NPM": data_consumer_first_order_violations_linear_npm},
                "Avg Bellman Error":                {"GAP": data_avg_bellman_error_linear_gap,
                                                  "NPM": data_avg_bellman_error_linear_npm},
               "Exploitability":                   {"GAP": exploitabilities_gap,
                                                     "NPM": exploitabilities_npm}

               }


folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# Save the dictionaries as files inside the folder
data_linear_file = os.path.join(folder_name, "data_linear.pkl")

# Save the dictionaries as files
with open(data_linear_file, "wb") as f:
    pickle.dump(data_linear, f)

# ===== CELL 55 =====
plot_loss_overlay_dict(data_linear, "Linear Economy")
# gap_lr = 1e-5
# br_lr = 1e-5
# npm_lr = 1e-4
# exp_lr = 5e-5

# ===== CELL 57 =====
num_samples_normal = 20
prng = hk.PRNGSequence(SEED)

num_samples = 1
num_epochs_exp = 1000
num_episodes = 30
gap_lr = 1e-5
br_lr = 1e-5
npm_lr = 1e-4
exp_lr = 5e-5
exp_lr = 5e-5
print_iter = 200

excess_demand_violations = []
consumer_first_order_violations = []
total_first_order_violations = []
avg_bellman_errors = []
exploitabilities = []
economy = economy_linear

for i in range(num_samples_normal):
    print(f"----------------------------------------Sample {i}-----------------------------------------")
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_params = eqm_network.init(next(prng), economy_linear.get_initial_state(next(prng)), economy_linear)
    eqm_generator = Policy(eqm_network, eqm_params)
    eqm_policy = lambda s: eqm_generator(s, economy)

    excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    total_first_order_loss = excess_demand_violation + consumer_first_order_violation #type: ignore
    avg_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    exploitability, br_policy = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, print_iter=print_iter)
    if not (jnp.isnan(jnp.array(excess_demand_violation)) or jnp.isnan(jnp.array(consumer_first_order_violation)) or jnp.isnan(jnp.array(avg_bellman_error)) or jnp.isnan(jnp.array(exploitability[-1]))):
      print(excess_demand_violation)
      print(consumer_first_order_violation)
      print(avg_bellman_error)
      print("There is no nan! Store it.")
      excess_demand_violations.append(excess_demand_violation)
      consumer_first_order_violations.append(consumer_first_order_violation)
      total_first_order_violations.append(total_first_order_loss)
      avg_bellman_errors.append(avg_bellman_error)
      exploitabilities.append(exploitability[-1])



# ===== CELL 58 =====
avg_excess_demand_violation = np.mean(excess_demand_violations)
avg_consumer_first_order_violation = np.mean(consumer_first_order_violations)
avg_total_first_order_loss = np.mean(total_first_order_loss)
avg_avg_bellman_error = np.mean(np.clip(avg_bellman_errors, a_min=1e-20, a_max=1e6))
avg_exploitability = np.mean(np.clip(exploitabilities, a_min=1e-20, a_max=1e6))

normal_data_linear = {"Total First Order Violation":      total_first_order_loss,
                   "Excess Demand Violation":          excess_demand_violations,
                   "Consumer First-Order Violation":   consumer_first_order_violations,
                   "Avg Bellman Error":                avg_bellman_errors,
                   "Exploitability":                   exploitabilities}

avg_data_linear = {"Total First Order Violation":      avg_total_first_order_loss,
                   "Excess Demand Violation":          avg_excess_demand_violation,
                   "Consumer First-Order Violation":   avg_consumer_first_order_violation,
                   "Avg Bellman Error":                avg_avg_bellman_error,
                   "Exploitability":                   avg_exploitability}

folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# Save the dictionaries as files inside the folder
avg_data_linear_file = os.path.join(folder_name, "avg_data_linear.pkl")
normal_data_linear_file = os.path.join(folder_name, "normal_data_linear.pkl")

# Save the dictionaries as files
with open(avg_data_linear_file, "wb") as f:
    pickle.dump(avg_data_linear, f)
with open(normal_data_linear_file, "wb") as f:
    pickle.dump(normal_data_linear, f)

# ===== CELL 59 =====
# prompt: Normalize each data entry in data_linear by the average value in avg_data_linear

import pickle

# Load the data
with open("data/data_linear.pkl", "rb") as f:
    data_linear = pickle.load(f)

# Load the average data
with open("data/avg_data_linear.pkl", "rb") as f:
    avg_data_linear = pickle.load(f)

# Normalize the data
normalized_data_linear = {}
for key, value in data_linear.items():
    normalized_data_linear[key] = {}
    for subkey, subvalue in value.items():
        normalized_data_linear[key][subkey] = np.array(subvalue) / avg_data_linear[key]



# ===== CELL 60 =====
plot_loss_overlay_dict(normalized_data_linear, "Normalized Linear Economy")

# ===== CELL 61 =====
three_normalized_data_linear = {"Total First Order Violation":      normalized_data_linear["Total First Order Violation"],
                   "Avg Bellman Error":                normalized_data_linear["Avg Bellman Error"],
                   "Exploitability":                  normalized_data_linear["Exploitability"]}

one_normalized_data_linear = {"Exploitability":                  normalized_data_linear["Exploitability"]}


# ===== CELL 62 =====
print_iter = 200
plot_loss_overlay_dict(three_normalized_data_linear, print_iter, "Linear Economy")
plot_loss_overlay_dict(one_normalized_data_linear, print_iter, "Linear Economy")

# ===== CELL 64 =====
# pyright: reportPrivateImportUsage = none

# Market parameters
key = jax.random.PRNGKey(SEED)

max_supply = 1.0
commod_price_sum_space = 10.0
num_consumers = 10
num_commods = 10
num_assets = 1
num_world_states = 5
util_type = "linear"
discount = 0.9
consumer_endow_range = (0.1*max_supply/(num_consumers), max_supply/(num_consumers))
consumer_type_range = (1.0, 5.0)
asset_return_range = (0.5, 1.1)
asset_price_range = (ZERO_CLIP_MIN, max_supply)
portfolio_range = (-commod_price_sum_space, commod_price_sum_space)


asset_return = jax.random.uniform(key, shape=(num_world_states, num_assets, num_commods), minval = asset_return_range[0], maxval = asset_return_range[1])

world_state_probs = (1/num_world_states)*jnp.ones(num_world_states)
income_rate = jnp.ones(num_consumers*num_commods).reshape(num_consumers, num_commods)/(num_consumers*num_commods)*0.2

@jax.jit
def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> State:
    key, subkey = jax.random.split(key)
    world_state = state.world_state

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    # Get next world state
    next_world_state = jax.random.choice(key, jnp.arange(num_world_states), p = world_state_probs)
    # next_world_state =  0

    # Get next consumer endowments
    next_consumer_endow = income_rate + jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    # next_consumer_endow = jnp.ones((num_consumers, num_commods))*consumer_endow_range[0]
    next_consumer_endow = jnp.clip(next_consumer_endow, consumer_endow_range[0], consumer_endow_range[1])

    # Get next consumer types
    next_consumer_type = consumer_type
    next_consumer_type = jax.tree_util.tree_map( lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]), consumer_type)

    return state.replace_state(next_world_state, consumer_endow = next_consumer_endow, consumer_type = next_consumer_type)

@jax.jit
def init_state_function(economy: MarkovEconomy, key: jax.random.PRNGKey) -> State:
    # key, subkey = jax.random.split(key)
    key, subkey = jax.random.split(jax.random.PRNGKey(SEED))

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    init_world_state = jnp.array(0)
    # jax.random.choice(key, jnp.arange(num_world_states, dtype = int), p = world_state_probs)

    # Get next consumer endowments
    init_consumer_endow = jax.random.uniform(key, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis = 0, keepdims= True)

    # Get next consumer types
    init_consumer_valuation = jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_type_range[0], maxval = consumer_type_range[1])
    init_consumer_type = {
        "valuation": init_consumer_valuation
    }

    return State(init_world_state, SpotMarket(init_consumer_endow, init_consumer_type))


economy_linear = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, asset_return_range, commod_price_sum_space, asset_price_range, portfolio_range)


# ===== CELL 67 =====
br_lr_sweep = [5e-4]
num_samples = 10
num_epochs = 1000
num_episodes = 30
print_iter = 100

prng = hk.PRNGSequence(SEED)
eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
eqm_params = eqm_network.init(next(prng), economy_linear.get_initial_state(next(prng)), economy_linear)

data_exp_cumul_regrets_linear = {f"Br lr: {br_lr}": [] for br_lr in br_lr_sweep}
for br_lr in br_lr_sweep:
    print(f"==================== EBr lr: {br_lr} ====================")
    cumul_regrets, br_policy = compute_exploitability(economy_linear, eqm_params, br_lr, num_epochs, num_samples, num_episodes, print_iter=print_iter)
    data_exp_cumul_regrets_linear[f"Br lr: {br_lr}"] = cumul_regrets

# ===== CELL 68 =====
plot_loss_dict(data_exp_cumul_regrets_linear, "Cumulative Regret")

# ===== CELL 70 =====
# Initialize training parameters
eqm_lr_sweep = [1e-4, 1e-5, 5e-5]
br_lr_sweep = [1e-4, 1e-5, 5e-5]
exp_lr = 1e-4



# eqm_lr_sweep = [1e-5, 1e-6, 1e-7]
# br_lr_sweep = [1e-4, 1e-5, 1e-6]


num_samples = 100
num_epochs = 2
batch_size = 1
num_epochs_exp = 800
num_episodes = 30
print_iter = 200

data_cumul_regrets_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_total_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_excess_demand_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_consumer_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_bellman_error_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_exploitabilities_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_max_bellman_errors_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
    print(f"==================== Eqm. lr: {eqm_lr}, Br lr: {br_lr} ====================")

    (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_error, max_bellman_errors), _, _, exploitabilities = exploitability_minimization(economy_linear, eqm_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=False)


    data_cumul_regrets_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = cumul_regrets
    data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = total_first_order_violations
    data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_bellman_error
    data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = exploitabilities
    data_max_bellman_errors_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = max_bellman_errors

# ===== CELL 71 =====


# Create the "data" folder if it doesn't exist
data_folder = "data/linear/gap"  # Update the path if needed
os.makedirs(data_folder, exist_ok=True)

# Define the dictionaries to store
data_to_store = {
    "data_cumul_regrets_linear_gap": data_cumul_regrets_linear_gap,
    "data_total_first_order_violations_linear_gap": data_total_first_order_violations_linear_gap,
    "data_avg_excess_demand_linear_gap": data_avg_excess_demand_linear_gap,
    "data_consumer_first_order_violations_linear_gap": data_consumer_first_order_violations_linear_gap,
    "data_avg_bellman_error_linear_gap": data_avg_bellman_error_linear_gap,
    "data_exploitabilities_linear_gap": data_exploitabilities_linear_gap
    "data_max_bellman_errors_linear_gap": data_max_bellman_errors_linear_gap
}


# Save each dictionary to a separate file in the "data" folder
for name, data in data_to_store.items():
    file_path = os.path.join(data_folder, f"{name}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

print("Dictionaries saved to Google Drive.")


# ===== CELL 72 =====
plot_loss_dict(data_cumul_regrets_linear_gap, "Cumulative Regret")
plot_loss_dict(data_total_first_order_violations_linear_gap, "Total First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_gap, " Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_gap, "First-Order Consumer Violation")
plot_loss_dict(data_avg_bellman_error_linear_gap, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_gap, "Exploitabilities")

# ===== CELL 74 =====
# Initialize training parameters
eqm_lr_sweep = [5e-6, 2.5e-6]
br_lr_sweep = [1e-2]
exp_lr = 1e-4



num_samples = 8
num_epochs = 1000
num_epochs_exp = 800
num_epochs_nested = 10
num_episodes = 30
print_iter = 200

data_cumul_regrets_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_total_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_excess_demand_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_consumer_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_bellman_error_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_exploitabilities_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
    print(f"==================== Eqm. lr: {eqm_lr}, Br lr: {br_lr} ====================")

    (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_error), _, _, exploitabilities = nested_exploitability_minimization(economy_linear, eqm_lr, br_lr, exp_lr, num_epochs, num_epochs_nested, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=False)


    data_cumul_regrets_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = cumul_regrets
    data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = total_first_order_violations
    data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_bellman_error
    data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = exploitabilities

# ===== CELL 75 =====


# Create the "data" folder if it doesn't exist
data_folder = "data/linear/gap"  # Update the path if needed
os.makedirs(data_folder, exist_ok=True)

# Define the dictionaries to store
data_to_store = {
    "data_cumul_regrets_linear_gap": data_cumul_regrets_linear_gap,
    "data_total_first_order_violations_linear_gap": data_total_first_order_violations_linear_gap,
    "data_avg_excess_demand_linear_gap": data_avg_excess_demand_linear_gap,
    "data_consumer_first_order_violations_linear_gap": data_consumer_first_order_violations_linear_gap,
    "data_avg_bellman_error_linear_gap": data_avg_bellman_error_linear_gap,
    "data_exploitabilities_linear_gap": data_exploitabilities_linear_gap
}


# Save each dictionary to a separate file in the "data" folder
for name, data in data_to_store.items():
    file_path = os.path.join(data_folder, f"{name}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

print("Dictionaries saved to Google Drive.")


# ===== CELL 76 =====
plot_loss_dict(data_cumul_regrets_linear_gap, "Cumulative Regret")
plot_loss_dict(data_total_first_order_violations_linear_gap, "Total First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_gap, " Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_gap, "First-Order Consumer Violation")
plot_loss_dict(data_avg_bellman_error_linear_gap, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_gap, "Exploitabilities")

# ===== CELL 78 =====
# Initialize training parameters
eqm_lr_sweep = [2.5e-5]
exp_lr=1e-4
balance_constant_sweep = [0.5]

num_samples = 100
num_epochs = 1000
num_epochs_exp = 800
num_episodes = 30
print_iter = 200




data_total_first_order_violations_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_avg_excess_demand_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_consumer_first_order_violations_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_avg_bellman_error_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_exploitabilities_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
for eqm_lr, balance_const  in product(eqm_lr_sweep, balance_constant_sweep):
    print(f"==================== Eqm lr: {eqm_lr}, Balance: {balance_const} ====================")

    (total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors), _, exploitabilities = neural_projection_method(economy_linear, eqm_lr, exp_lr, balance_const, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit = False)


    data_total_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = total_first_order_violations
    data_avg_excess_demand_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = avg_bellman_errors
    data_exploitabilities_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = exploitabilities

# ===== CELL 79 =====
plot_loss_dict(data_total_first_order_violations_linear_npm, "First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_npm, "Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_npm, "Consumer First-Order Violation")
plot_loss_dict(data_avg_bellman_error_linear_npm, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_npm, "Exploitabilities")

# ===== CELL 81 =====
import time

# ===== CELL 82 =====
# Initialize training parameters
num_samples_gap = 100
num_samples_npm = 10
num_epochs = 2000 #2000
num_epochs_exp = 1000 #1000
num_episodes = 30
gap_lr = 1e-5
br_lr = 1e-5
npm_lr = 5e-5
exp_lr = 7.5e-4
balance_constant = 0.5
print_iter = 200

start_time = time.time()
(data_cumul_regrets_linear_gap, data_total_first_order_violations_linear_gap, data_avg_excess_demand_linear_gap, data_consumer_first_order_violations_linear_gap, data_avg_bellman_error_linear_gap, data_max_bellman_errors_linear_gap, _), _, _, exploitabilities_gap = exploitability_minimization(economy_linear, gap_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples_gap, num_episodes, print_iter = print_iter, compute_exploit = True)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
data_runtime_gap = end_time - start_time

start_time = time.time()
(data_total_first_order_violations_linear_npm, data_avg_excess_demand_linear_npm, data_consumer_first_order_violations_linear_npm, data_avg_bellman_error_linear_npm, data_max_bellman_errors_linear_npm), _, exploitabilities_npm  = neural_projection_method(economy_linear, npm_lr, exp_lr, balance_constant, num_epochs, num_epochs_exp, num_samples_npm, num_episodes, print_iter = print_iter, compute_exploit=True)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
data_runtime_npm = end_time - start_time

data_linear = {"Total First Order Violation":       {"GAP": data_total_first_order_violations_linear_gap,
                                                     "NPM": data_total_first_order_violations_linear_npm},
                "Excess Demand Violation":          {"GAP": data_avg_excess_demand_linear_gap,
                                                     "NPM": data_avg_excess_demand_linear_npm},
                "Consumer First-Order Violation":   {"GAP": data_consumer_first_order_violations_linear_gap,
                                                     "NPM": data_consumer_first_order_violations_linear_npm},
                "Avg Bellman Error":                {"GAP": data_avg_bellman_error_linear_gap,
                                                  "NPM": data_avg_bellman_error_linear_npm},
               "Exploitability":                   {"GAP": exploitabilities_gap,
                                                     "NPM": exploitabilities_npm},
               "Max Bellman Error":                {"GAP": data_max_bellman_errors_linear_gap,
                                                     "NPM": data_max_bellman_errors_linear_npm},
               "Runtime":                          {"GAP": data_runtime_gap,
                                                     "NPM": data_runtime_npm}
               }

data_linear_exp4 = {"Total First Order Violation":       data_total_first_order_violations_linear_gap,
                "Excess Demand Violation":          data_avg_excess_demand_linear_gap,
                "Consumer First-Order Violation":   data_consumer_first_order_violations_linear_gap,
                "Avg Bellman Error":                data_avg_bellman_error_linear_gap,
               "Exploitability":                   exploitabilities_gap,
               "Max Bellman Error":                data_max_bellman_errors_linear_gap,
               }

# print(f"time taken: GAP: {data_runtime_gap}, NPM: {data_runtime_npm}")
folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# # Save the dictionaries as files inside the folder
# data_linear_file = os.path.join(folder_name, "data_linear_stochastic_withmax.pkl")

# # Save the dictionaries as files
# with open(data_linear_file, "wb") as f:
#     pickle.dump(data_linear, f)

# ===== CELL 83 =====
print(data_linear_exp4["Exploitability"])

# ===== CELL 84 =====
plot_loss_dict(data_linear_exp4, "Linear Economy")

# ===== CELL 85 =====
# plot_loss_overlay_dict(data_linear, "Linear Economy")
max_bellman_errors = {"Max Bellman Error": data_linear["Max Bellman Error"]}
plot_loss_overlay_dict(max_bellman_errors, 200, "Linear Economy")
# gap_lr = 1e-5
# br_lr = 1e-5
# npm_lr = 1e-4
# exp_lr = 5e-5

# ===== CELL 87 =====
num_samples_normal = 20
prng = hk.PRNGSequence(SEED)

num_samples = 10
num_epochs_exp = 1000
num_episodes = 30
gap_lr = 1e-5
br_lr = 1e-5
npm_lr = 1e-4
exp_lr = 7.5e-4
print_iter = 200

excess_demand_violations = []
consumer_first_order_violations = []
total_first_order_violations = []
avg_bellman_errors = []
max_bellman_errors = []
exploitabilities = []
economy = economy_linear

for i in range(num_samples_normal):
    print(f"----------------------------------------Sample {i}-----------------------------------------")
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_params = eqm_network.init(next(prng), economy_linear.get_initial_state(next(prng)), economy_linear)
    eqm_generator = Policy(eqm_network, eqm_params)
    eqm_policy = lambda s: eqm_generator(s, economy)

    excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    total_first_order_loss = excess_demand_violation + consumer_first_order_violation #type: ignore
    avg_bellman_error, max_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    exploitability, br_policy = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, print_iter=print_iter)
    if not (jnp.isnan(jnp.array(excess_demand_violation)) or jnp.isnan(jnp.array(consumer_first_order_violation)) or jnp.isnan(jnp.array(avg_bellman_error)) or jnp.isnan(jnp.array(exploitability[-1]))):
      print(excess_demand_violation)
      print(consumer_first_order_violation)
      print(avg_bellman_error)
      print(max_bellman_error)
      print("There is no nan! Store it.")
      excess_demand_violations.append(excess_demand_violation)
      consumer_first_order_violations.append(consumer_first_order_violation)
      total_first_order_violations.append(total_first_order_loss)
      avg_bellman_errors.append(avg_bellman_error)
      max_bellman_errors.append(max_bellman_error)
      exploitabilities.append(exploitability[-1])



# ===== CELL 88 =====
avg_excess_demand_violation = np.mean(excess_demand_violations)
avg_consumer_first_order_violation = np.mean(consumer_first_order_violations)
avg_total_first_order_loss = np.mean(total_first_order_loss)
avg_avg_bellman_error = np.mean(np.clip(avg_bellman_errors, a_min=1e-20, a_max=1e6))
avg_max_bellman_error = np.mean(np.clip(max_bellman_errors, a_min=1e-20, a_max=1e6))
avg_exploitability = np.mean(np.clip(exploitabilities, a_min=1e-20, a_max=1e6))

normal_data_linear_stochastic = {"Total First Order Violation":      total_first_order_loss,
                   "Excess Demand Violation":          excess_demand_violations,
                   "Consumer First-Order Violation":   consumer_first_order_violations,
                   "Avg Bellman Error":                avg_bellman_errors,
                    "Max Bellman Error":                max_bellman_errors,
                   "Exploitability":                   exploitabilities}

avg_data_linear_stochastic = {"Total First Order Violation":      avg_total_first_order_loss,
                   "Excess Demand Violation":          avg_excess_demand_violation,
                   "Consumer First-Order Violation":   avg_consumer_first_order_violation,
                   "Avg Bellman Error":                avg_avg_bellman_error,
                  "Max Bellman Error":                avg_max_bellman_error,
                   "Exploitability":                   avg_exploitability}

folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# Save the dictionaries as files inside the folder
avg_data_linear_file = os.path.join(folder_name, "avg_data_linear_stochastic_withmax.pkl")
normal_data_linear_file = os.path.join(folder_name, "normal_data_linear_stochastic_withmax.pkl")

# Save the dictionaries as files
with open(avg_data_linear_file, "wb") as f:
    pickle.dump(avg_data_linear_stochastic, f)
with open(normal_data_linear_file, "wb") as f:
    pickle.dump(normal_data_linear_stochastic, f)



# ===== CELL 89 =====
# prompt: Normalize each data entry in data_linear by the average value in avg_data_linear

import pickle

# Load the data
with open("data/data_linear_stochastic_withmax.pkl", "rb") as f:
    data_linear = pickle.load(f)

# Load the average data
with open("data/avg_data_linear_stochastic_withmax.pkl", "rb") as f:
    avg_data_linear = pickle.load(f)

# Normalize the data
normalized_data_linear = {}
for key, value in data_linear.items():
    if key == "Runtime":
       continue
    normalized_data_linear[key] = {}
    for subkey, subvalue in value.items():
        normalized_data_linear[key][subkey] = np.array(subvalue) / avg_data_linear[key]

print(data_linear["Exploitability"]["GAP"])

# ===== CELL 90 =====
print_iter = 200
plot_loss_overlay_dict(normalized_data_linear, print_iter, "Linear Economy")

# ===== CELL 91 =====
three_normalized_data_linear = {"Total First Order Violation":      normalized_data_linear["Total First Order Violation"],
                   "Avg Bellman Error":                normalized_data_linear["Avg Bellman Error"],
                   "Exploitability":                  normalized_data_linear["Exploitability"]}

one_normalized_data_linear = {"Exploitability":                  normalized_data_linear["Exploitability"]}


# ===== CELL 92 =====
print_iter = 200
plot_loss_overlay_dict(three_normalized_data_linear, print_iter, "Linear Economy")
plot_loss_overlay_dict(one_normalized_data_linear, print_iter, "Linear Economy")

# ===== CELL 94 =====


# ===== CELL 96 =====
# pyright: reportPrivateImportUsage = none

# Market parameters
key = jax.random.PRNGKey(SEED)

max_supply = 1.0
commod_price_sum_space = 10.0
num_consumers = 10
num_commods = 10
num_assets = 1
num_world_states = 5
util_type = "linear"
discount = 0.9
consumer_endow_range = (0.1*max_supply/(num_consumers), max_supply/(num_consumers))
consumer_type_range = (1.0, 5.0)
asset_return_range = (0.5, 1.1)
asset_price_range = (ZERO_CLIP_MIN, max_supply)
portfolio_range = (-commod_price_sum_space, commod_price_sum_space)


asset_return = jax.random.uniform(key, shape=(num_world_states, num_assets, num_commods), minval = asset_return_range[0], maxval = asset_return_range[1]) / (5* num_commods)

world_state_probs = (1/num_world_states)*jnp.ones(num_world_states)
income_rate = jnp.ones(num_consumers*num_commods).reshape(num_consumers, num_commods)/(num_consumers*num_commods)*1.5

@jax.jit
def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> State:
    key, subkey = jax.random.split(key)
    world_state = state.world_state

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    # Get next world state
    next_world_state = jax.random.choice(key, jnp.arange(num_world_states), p = world_state_probs)
    # next_world_state =  0

    # Get next consumer endowments
    next_consumer_endow = income_rate + jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    # next_consumer_endow = jnp.ones((num_consumers, num_commods))*consumer_endow_range[0]
    next_consumer_endow = jnp.clip(next_consumer_endow, consumer_endow_range[0], consumer_endow_range[1])

    # Get next consumer types
    next_consumer_type = consumer_type
    next_consumer_type = jax.tree_util.tree_map( lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]), consumer_type)

    return state.replace_state(next_world_state, consumer_endow = next_consumer_endow, consumer_type = next_consumer_type)

@jax.jit
def init_state_function(economy: MarkovEconomy, key: jax.random.PRNGKey) -> State:
    # key, subkey = jax.random.split(key)
    key, subkey = jax.random.split(jax.random.PRNGKey(SEED))

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    init_world_state = jnp.array(0)
    # jax.random.choice(key, jnp.arange(num_world_states, dtype = int), p = world_state_probs)

    # Get next consumer endowments
    init_consumer_endow = jax.random.uniform(key, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis = 0, keepdims= True)

    # Get next consumer types
    init_consumer_valuation = jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_type_range[0], maxval = consumer_type_range[1])
    init_consumer_type = {
        "valuation": init_consumer_valuation
    }

    return State(init_world_state, SpotMarket(init_consumer_endow, init_consumer_type))


economy_linear_low_return = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 0.8, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 0.8, asset_return_range[1] * 0.8), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)
economy_linear_normal_return = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 1, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 1, asset_return_range[1] * 1), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)
economy_linear_high_return = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 10.0, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 10.0, asset_return_range[1] * 10.0), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)

# ===== CELL 97 =====
# Market parameters
key = jax.random.PRNGKey(SEED)

max_supply = 1.0
commod_price_sum_space = 10.0
num_consumers = 10
num_commods = 10
num_assets = 1
num_world_states = 5
util_type = "linear"
discount = 0.9

consumer_endow_range = (0.1 * max_supply / num_consumers,
                        max_supply / num_consumers)
consumer_type_range = (1.0, 5.0)

asset_price_range = (ZERO_CLIP_MIN, max_supply)
portfolio_range = (-commod_price_sum_space, commod_price_sum_space)

# ----------------------------------------------------------------------
# World state: ONLY used for asset returns
# ----------------------------------------------------------------------
world_state_probs = (1 / num_world_states) * jnp.ones(num_world_states)
# Think of this as "asset payoff regime", but it does NOT affect endowments
world_quality = jnp.linspace(-1.0, 1.0, num_world_states)  # -1, ..., 1

# ----------------------------------------------------------------------
# Asset returns: depend on world state, not on endowments
# Keep them in a realistic band near 1.0 (e.g. 0.9–1.1)
# ----------------------------------------------------------------------
base_gross_return = 1.0    # average gross return per period
spread = 0.08              # dependence on world state (8% up/down)
noise_scale = 0.01         # small cross-commodity noise

key, asset_key = jax.random.split(key)

quality_grid = world_quality[:, None, None]   # (S, 1, 1)
# world_quality = -1 → base + spread (higher return)
# world_quality = +1 → base - spread (lower return)
state_return_level = base_gross_return + (-quality_grid) * spread

asset_noise = jax.random.normal(
    asset_key,
    shape=(num_world_states, num_assets, num_commods)
) * noise_scale

raw_asset_return = state_return_level + asset_noise

# Clip to a modest band around 1.0
asset_return_min = 0.9
asset_return_max = 1.1
asset_return = jnp.clip(
    raw_asset_return,
    a_min=asset_return_min,
    a_max=asset_return_max
)
asset_return_range = (asset_return_min, asset_return_max)

# ----------------------------------------------------------------------
# Baseline income: small positive flow each period (independent of state)
# ----------------------------------------------------------------------
income_rate = (
    jnp.ones(num_consumers * num_commods)
    .reshape(num_consumers, num_commods)
    / (num_consumers * num_commods)
    * 1.5
)

# Convenience: mid-point of endowment range for persistence dynamics
endow_mid = (consumer_endow_range[0] + consumer_endow_range[1]) / 2.0

# ----------------------------------------------------------------------
# Transition function: endowments follow a persistent (AR(1)-style) process,
# independent of world state
# ----------------------------------------------------------------------
@jax.jit
def transition_function(
    economy: MarkovEconomy,
    state: State,
    consumption: jnp.ndarray,
    portfolio: jnp.ndarray,
    key: jax.random.PRNGKey,
) -> State:
    key, subkey_state, subkey_noise = jax.random.split(key, 3)

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    # --- Next world state: depends only on world_state_probs ---
    next_world_state = jax.random.choice(
        subkey_state,
        jnp.arange(num_world_states),
        p=world_state_probs
    )

    # --- Endowment process: persistent + idiosyncratic noise, no dependence on world state ---
    # AR(1)-style: e_{t+1} = μ + ρ (e_t - μ) + shock
    rho = 0.8  # persistence; tune in [0,1)
    mu = endow_mid

    # Mean-reverting term
    mean_revert = mu + rho * (consumer_endow - mu)

    # Idiosyncratic noise: non-uniform, but independent of world_state
    noise_scale = 0.2 * (consumer_endow_range[1] - consumer_endow_range[0])
    shocks = jax.random.normal(subkey_noise, shape=(num_consumers, num_commods)) * noise_scale

    raw_next_endow = mean_revert + shocks

    # Add small income floor to prevent permanent "death"
    next_consumer_endow = income_rate + raw_next_endow

    # Clip to keep in a reasonable band
    min_endow = consumer_endow_range[0] * 0.5
    max_endow = consumer_endow_range[1] * 3.0
    next_consumer_endow = jnp.clip(next_consumer_endow, a_min=min_endow, a_max=max_endow)

    # --- Types remain within [type_min, type_max] ---
    next_consumer_type = jax.tree_util.tree_map(
        lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]),
        consumer_type,
    )

    return state.replace_state(
        next_world_state,
        consumer_endow=next_consumer_endow,
        consumer_type=next_consumer_type,
    )

# ----------------------------------------------------------------------
# Initial state: same spirit as before
# ----------------------------------------------------------------------
@jax.jit
def init_state_function(economy: MarkovEconomy, key: jax.random.PRNGKey) -> State:
    # For reproducibility, stick with SEED if you want deterministic init
    key_endow, key_type = jax.random.split(jax.random.PRNGKey(SEED), 2)

    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    consumer_endow_range = economy.consumer_endow_range

    # Start at world_state 0 (arbitrary), consistent with asset_return[0]
    init_world_state = jnp.array(0)

    # Initial endowments: random but normalized per good
    init_consumer_endow = jax.random.uniform(
        key_endow,
        shape=(num_consumers, num_commods),
        minval=consumer_endow_range[0],
        maxval=consumer_endow_range[1],
    )
    init_consumer_endow = init_consumer_endow / jnp.sum(
        init_consumer_endow, axis=0, keepdims=True
    )

    # Cobb–Douglas valuations via Dirichlet
    init_consumer_valuation = jax.random.dirichlet(
        key_type, jnp.ones(num_commods), (num_consumers,)
    )
    init_consumer_type = {"valuation": init_consumer_valuation}

    return State(init_world_state, SpotMarket(init_consumer_endow, init_consumer_type))


new_economy_linear_low_return = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 0.5, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 0.5, asset_return_range[1] * 0.5), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)
new_economy_linear_normal_return = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 1, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 1, asset_return_range[1] * 1), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)
new_economy_linear_high_return = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 2.0, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 5.0, asset_return_range[1] * 5.0), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)


# ===== CELL 100 =====
print(new_economy_linear_normal_return.asset_return)

# ===== CELL 101 =====
economy = new_economy_linear_normal_return

br_lr_sweep = [7.5e-4]
num_samples = 10
num_epochs = 1000
num_episodes = 30
print_iter = 100

prng = hk.PRNGSequence(35786)
eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)

data_exp_cumul_regrets_linear = {f"Br lr: {br_lr}": [] for br_lr in br_lr_sweep}
for br_lr in br_lr_sweep:
    print(f"==================== EBr lr: {br_lr} ====================")
    cumul_regrets, br_policy = compute_exploitability(economy, eqm_params, br_lr, num_epochs, num_samples, num_episodes, print_iter=print_iter)
    data_exp_cumul_regrets_linear[f"Br lr: {br_lr}"] = cumul_regrets

# ===== CELL 102 =====
plot_loss_dict(data_exp_cumul_regrets_linear, "Cumulative Regret")

# ===== CELL 104 =====
economy_linear = new_economy_linear_normal_return
# Initialize training parameters
# eqm_lr_sweep = [5e-6]
# br_lr_sweep = [5e-6]
exp_lr = 7.5e-4



eqm_lr_sweep = [1e-5, 1e-6, 1e-7]
br_lr_sweep = [1e-4, 1e-5, 1e-6]


num_samples = 100
num_epochs = 1000
batch_size = 1
num_epochs_exp = 800
num_episodes = 30
print_iter = 200

data_cumul_regrets_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_total_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_excess_demand_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_consumer_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_bellman_error_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_exploitabilities_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_max_bellman_errors_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
    print(f"==================== Eqm. lr: {eqm_lr}, Br lr: {br_lr} ====================")

    (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_error, max_bellman_errors, _), _, _, exploitabilities = exploitability_minimization(economy_linear, eqm_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=True)


    data_cumul_regrets_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = cumul_regrets
    data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = total_first_order_violations
    data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_bellman_error
    data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = exploitabilities
    data_max_bellman_errors_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = max_bellman_errors

# ===== CELL 105 =====
dict_names = ["Cumulative Regret", "Total First-Order Violation", "Average Bellman Error", "Exploitabilities"]
plot_loss_dicts([data_cumul_regrets_linear_gap, data_total_first_order_violations_linear_gap, data_avg_bellman_error_linear_gap, data_exploitabilities_linear_gap], print_iter, dict_names)

# ===== CELL 106 =====
plot_loss_dict(data_cumul_regrets_linear_gap, "Cumulative Regret")
plot_loss_dict(data_total_first_order_violations_linear_gap, "Total First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_gap, " Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_gap, "First-Order Consumer Violation")
plot_loss_dict(data_avg_bellman_error_linear_gap, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_gap, "Exploitabilities")

# ===== CELL 107 =====


# Create the "data" folder if it doesn't exist
data_folder = "data/linear/gap"  # Update the path if needed
os.makedirs(data_folder, exist_ok=True)

# Define the dictionaries to store
data_to_store = {
    "data_cumul_regrets_linear_gap": data_cumul_regrets_linear_gap,
    "data_total_first_order_violations_linear_gap": data_total_first_order_violations_linear_gap,
    "data_avg_excess_demand_linear_gap": data_avg_excess_demand_linear_gap,
    "data_consumer_first_order_violations_linear_gap": data_consumer_first_order_violations_linear_gap,
    "data_avg_bellman_error_linear_gap": data_avg_bellman_error_linear_gap,
    "data_exploitabilities_linear_gap": data_exploitabilities_linear_gap
    "data_max_bellman_errors_linear_gap": data_max_bellman_errors_linear_gap
}


# Save each dictionary to a separate file in the "data" folder
for name, data in data_to_store.items():
    file_path = os.path.join(data_folder, f"{name}.pkl")
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)

print("Dictionaries saved to Google Drive.")


# ===== CELL 109 =====
import time

# ===== CELL 110 =====
print(new_economy_linear_normal_return.asset_return)

# ===== CELL 111 =====
# Initialize training parameters
economy_linear = new_economy_linear_high_return
num_samples_gap = 100
num_epochs = 2000 #2000
num_epochs_exp = 1000 #1000
num_episodes = 30
gap_lr = 1e-6
br_lr = 1e-5
# npm_lr = 5e-6
exp_lr = 7.5e-4
balance_constant = 0.5
print_iter = 100

start_time = time.time()
(data_cumul_regrets_linear_gap_high, data_total_first_order_violations_linear_gap_high, data_avg_excess_demand_linear_gap_high, data_consumer_first_order_violations_linear_gap_high, data_avg_bellman_error_linear_gap_high, data_max_bellman_errors_linear_gap_high, eqm_params_hist_linear_gap_high), eqm_policy, br_policy, exploitabilities_gap_high = exploitability_minimization(economy_linear, gap_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples_gap, num_episodes, print_iter = print_iter, compute_exploit = True)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
data_runtime_gap_high = end_time - start_time

# start_time = time.time()
# (data_total_first_order_violations_linear_npm, data_avg_excess_demand_linear_npm, data_consumer_first_order_violations_linear_npm, data_avg_bellman_error_linear_npm, data_max_bellman_errors_linear_npm), _, exploitabilities_npm  = neural_projection_method(economy_linear, npm_lr, exp_lr, balance_constant, num_epochs, num_epochs_exp, num_samples_npm, num_episodes, print_iter = print_iter, compute_exploit=True)
# end_time = time.time()
# print(f"Time taken: {end_time - start_time} seconds")
# data_runtime_npm = end_time - start_time

new_data_linear_exp4_normal = {"Total First Order Violation":       data_total_first_order_violations_linear_gap_high,
                "Excess Demand Violation":          data_avg_excess_demand_linear_gap_high,
                "Consumer First-Order Violation":   data_consumer_first_order_violations_linear_gap_high,
                "Avg Bellman Error":                data_avg_bellman_error_linear_gap_high,
               "Exploitability":                   exploitabilities_gap_high,
               "Max Bellman Error":                data_max_bellman_errors_linear_gap_high,
               "Runtime":                         data_runtime_gap_high,
                "Eqm Policy Params":                eqm_params_hist_linear_gap_high,
               }

print(f"time taken: high: {data_runtime_gap_high}")
folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# Save the dictionaries as files inside the folder
data_linear_file = os.path.join(folder_name, "new_exp4_linear_normal_2.pkl")

# Save the dictionaries as files
with open(data_linear_file, "wb") as f:
    pickle.dump(new_data_linear_exp4_normal, f)

# ===== CELL 112 =====
data_linear_exp4_for_plot = {
    key: value for key, value in new_data_linear_exp4_normal.items() if (key != "Eqm Policy Params" and key != "Runtime")
}
plot_loss_dict(data_linear_exp4_for_plot, "Linear Economy")

# ===== CELL 114 =====
# Read data_linear_exp4
with open("data/new_exp4_linear_normal_2.pkl", "rb") as f:
    data_linear_exp4_normal = pickle.load(f)
    eqm_params_hist_normal = data_linear_exp4_normal["Eqm Policy Params"]


economy = economy_linear_normal_return
prng = hk.PRNGSequence(SEED)

eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
eqm_params = eqm_params_hist_normal[-1]
eqm_generator = Policy(eqm_network, eqm_params)
eqm_policy = lambda s: eqm_generator(s, economy)

state = economy.get_initial_state(next(prng))
for i in range(10):
    commod_price, asset_price, consumption, portfolio = eqm_policy(state)
    reward, next_state = EconomySimulator.get_rewards_and_step(economy, state, commod_price, asset_price, consumption, portfolio, key)
    print(f"====================================== t={i} =====================================================")
    print(f"Endowment: {state.spot_market.consumer_endow}")
    print(f"Commodity Price: {commod_price}")
    print(f"Asset Price: {asset_price}")
    print(f"Consumption: {consumption}")
    print(f"Portfolio: {portfolio}")
    print(f"Expense on commodity: {consumption @ commod_price}")
    print(f"Expense on asset: {portfolio @ asset_price}")
    print(f"Fraction Expense on commodity = {(consumption @ commod_price) / (consumption @ commod_price + portfolio @ asset_price)}")
    state = next_state

# ===== CELL 115 =====
# Read data_linear_exp4
with open("data/new_exp4_linear_normal_2.pkl", "rb") as f:
    data_linear_exp4_normal = pickle.load(f)
    eqm_params_hist_normal = data_linear_exp4_normal["Eqm Policy Params"]

print_iter = 100
num_traj_samples = 50
num_episodes = 30
params_history = eqm_params_hist_normal  # From the previously loaded normal return experiment data
economy = economy_linear_normal_return # Ensure we use the correct economy object

# Function to collect trajectories
def collect_trajectory(economy: MarkovEconomy, eqm_params, num_traj_samples: int, num_episodes: int):
    key = jax.random.PRNGKey(SEED)
    trajectories = []
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_generator = Policy(eqm_network, eqm_params)
    eqm_policy = lambda s: eqm_generator(s, economy)

    keys = jax.random.split(key, num_traj_samples)
    for subkey in keys:
        trajectories.append(EconomySimulator.sample_trajectory(economy, eqm_policy, num_episodes, subkey))
    return trajectories

avg_raw_expenses = []
avg_percent_expenses = []
avg_effective_num_goods = []   # NEW: balance of consumption

print(f"Processing {len(params_history)} parameter sets...")

for i, params in enumerate(params_history):
    # Collect trajectories for the current policy
    trajectories = collect_trajectory(economy, params, num_traj_samples=50, num_episodes=30)

    sample_raw_expenses = []
    sample_percent_expenses = []
    sample_effective_num_goods = []  # NEW

    for traj in trajectories:
        # Calculate raw commodity expense
        # Shape: (num_episodes, num_consumers)
        raw_comm_expense = jnp.sum(traj.consumption * traj.commod_price[:, None, :], axis=-1)

        # Calculate asset expense
        # Shape: (num_episodes, num_consumers)
        asset_expense = jnp.sum(traj.portfolio * traj.asset_price[:, None, :], axis=-1)

        # Calculate total expense
        total_expense = raw_comm_expense + asset_expense



        # Calculate percentage of expense allocated to commodities
        # Adding a small epsilon to avoid division by zero if total_expense is 0
        percent_comm_expense = raw_comm_expense / (total_expense + 1e-10)


        # ---------------------------------------------------------
        # NEW: balance of consumption across goods
        # ---------------------------------------------------------
        # Spending per good: (T, I, J)
        spend_per_good = traj.consumption * traj.commod_price[:, None, :]

        # Total spending per agent-period: (T, I)
        total_spend = jnp.sum(spend_per_good, axis=-1)

        # Budget shares alpha_{ijt}: (T, I, J)
        # If total_spend is ~0, shares will be ~0 (since we add eps)
        shares = spend_per_good / (total_spend[:, :, None] + 1e-10)

        # Herfindahl index H_{it}: (T, I)
        hhi = jnp.sum(shares ** 2, axis=-1)

        # Effective number of goods N_eff = 1 / H: (T, I)
        effective_num_goods = 1.0 / (hhi + 1e-10)

        # Optionally, you can cap N_eff at num_commods for sanity:
        num_commods = economy.num_commods
        effective_num_goods = jnp.clip(effective_num_goods, 0.0, num_commods)


        # Mean over time and consumers for this trajectory
        sample_raw_expenses.append(jnp.mean(raw_comm_expense))
        sample_percent_expenses.append(jnp.mean(percent_comm_expense))
        sample_effective_num_goods.append(jnp.mean(effective_num_goods))

    # Average over all trajectory samples for this parameter set
    avg_raw_expenses.append(np.mean(sample_raw_expenses))
    avg_percent_expenses.append(np.mean(sample_percent_expenses))
    avg_effective_num_goods.append(np.mean(sample_effective_num_goods))




iterations = np.arange(len(avg_raw_expenses)) * print_iter  # Assuming print_iter=100

plt.figure(figsize=(10, 6))
plt.plot(iterations, avg_raw_expenses, marker='o', linestyle='-', color='b')
plt.xlabel('Training Iteration')
plt.ylabel('Average Expense on Commodity')
plt.title('Average Expense on Commodity vs. Training Iteration (High Return Economy)')
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(iterations, avg_percent_expenses, marker='o', linestyle='-', color='b')
plt.xlabel('Training Iteration')
plt.ylabel('Average Expense Fraction on Commodity')
plt.title('Average Expense Fraction on Commodity vs. Training Iteration (High Return Economy)')
plt.grid(True)
plt.show()


# NEW: Plot balance of consumption: effective number of goods
plt.figure(figsize=(10, 6))
plt.plot(iterations, avg_effective_num_goods, marker='o', linestyle='-', color='b')
plt.xlabel('Training Iteration')
plt.ylabel('Average Effective Number of Goods Consumed')
plt.title('Balance of Consumption vs. Training Iteration (High Return Economy)')
plt.grid(True)
plt.show()


print("Average Raw Expenses:", avg_raw_expenses)
print("Average Percent Expenses:", avg_percent_expenses)
print("Average Effective Number of Goods:", avg_effective_num_goods)


# ===== CELL 117 =====
# pyright: reportPrivateImportUsage = none

# Market parameters
key = jax.random.PRNGKey(SEED)

max_supply = 1.0
commod_price_sum_space = 10.0
num_consumers = 20
num_commods = 20
num_assets = 5
num_world_states = 10
util_type = "linear"
discount = 0.9
consumer_endow_range = (0.1*max_supply/(num_consumers), max_supply/(num_consumers))
consumer_type_range = (1.0, 5.0)
asset_return_range = (0.5, 1.1)
asset_price_range = (ZERO_CLIP_MIN, max_supply)
portfolio_range = (-commod_price_sum_space, commod_price_sum_space)


asset_return = jax.random.uniform(key, shape=(num_world_states, num_assets, num_commods), minval = asset_return_range[0], maxval = asset_return_range[1])

world_state_probs = (1/num_world_states)*jnp.ones(num_world_states)
income_rate = jnp.ones(num_consumers*num_commods).reshape(num_consumers, num_commods)/(num_consumers*num_commods)*0.2

@jax.jit
def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.random.PRNGKey) -> State:
    key, subkey = jax.random.split(key)
    world_state = state.world_state

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type

    # Get next world state
    next_world_state = jax.random.choice(key, jnp.arange(num_world_states), p = world_state_probs)
    # next_world_state =  0

    # Get next consumer endowments
    next_consumer_endow = income_rate + jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    # next_consumer_endow = jnp.ones((num_consumers, num_commods))*consumer_endow_range[0]
    next_consumer_endow = jnp.clip(next_consumer_endow, consumer_endow_range[0], consumer_endow_range[1])

    # Get next consumer types
    next_consumer_type = consumer_type
    next_consumer_type = jax.tree_util.tree_map( lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]), consumer_type)

    return state.replace_state(next_world_state, consumer_endow = next_consumer_endow, consumer_type = next_consumer_type)

@jax.jit
def init_state_function(economy: MarkovEconomy, key: jax.random.PRNGKey) -> State:
    # key, subkey = jax.random.split(key)
    key, subkey = jax.random.split(jax.random.PRNGKey(SEED))

    num_world_states = economy.num_world_states
    num_consumers = economy.num_consumers
    num_commods = economy.num_commods
    num_assets = economy.num_assets

    consumer_endow_range = economy.consumer_endow_range
    consumer_type_range = economy.consumer_type_range
    asset_return_range = economy.asset_return_range

    init_world_state = jnp.array(0)
    # jax.random.choice(key, jnp.arange(num_world_states, dtype = int), p = world_state_probs)

    # Get next consumer endowments
    init_consumer_endow = jax.random.uniform(key, shape=(num_consumers, num_commods), minval = consumer_endow_range[0], maxval = consumer_endow_range[1])
    init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis = 0, keepdims= True)

    # Get next consumer types
    init_consumer_valuation = jax.random.uniform(subkey, shape=(num_consumers, num_commods), minval = consumer_type_range[0], maxval = consumer_type_range[1])
    init_consumer_type = {
        "valuation": init_consumer_valuation
    }

    return State(init_world_state, SpotMarket(init_consumer_endow, init_consumer_type))


economy_linear = MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction(util_type), asset_return * 1, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, (asset_return_range[0] * 1, asset_return_range[1] * 1), commod_price_sum_space, asset_price_range, portfolio_range, commod_price_sum_space)


# ===== CELL 120 =====
br_lr_sweep = [1e-5, 1e-4, 5e-4]
num_samples = 10
num_epochs = 1000
num_episodes = 30
print_iter = 100

prng = hk.PRNGSequence(7368)
eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
eqm_params = eqm_network.init(next(prng), economy_linear.get_initial_state(next(prng)), economy_linear)

data_exp_cumul_regrets_linear = {f"Br lr: {br_lr}": [] for br_lr in br_lr_sweep}
for br_lr in br_lr_sweep:
    print(f"==================== EBr lr: {br_lr} ====================")
    cumul_regrets, br_policy = compute_exploitability(economy_linear, eqm_params, br_lr, num_epochs, num_samples, num_episodes, print_iter=print_iter)
    data_exp_cumul_regrets_linear[f"Br lr: {br_lr}"] = cumul_regrets

# ===== CELL 121 =====
plot_loss_dict(data_exp_cumul_regrets_linear, "Cumulative Regret")

# ===== CELL 123 =====
# Initialize training parameters
# eqm_lr_sweep = [1e-5]
# br_lr_sweep = [1e-5]
exp_lr = 5e-4



eqm_lr_sweep = [1e-5, 1e-6, 1e-7]
br_lr_sweep = [1e-4, 1e-5, 1e-6]


num_samples = 100
num_epochs = 1000
batch_size = 1
num_epochs_exp = 800
num_episodes = 30
print_iter = 200

data_cumul_regrets_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_total_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_excess_demand_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_consumer_first_order_violations_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_avg_bellman_error_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_exploitabilities_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
data_max_bellman_errors_linear_gap = {f"Eqm lr: {eqm_lr}, Br lr: {br_lr}": [] for eqm_lr, br_lr in product(eqm_lr_sweep, br_lr_sweep)}
for eqm_lr, br_lr  in product(eqm_lr_sweep, br_lr_sweep):
    print(f"==================== Eqm. lr: {eqm_lr}, Br lr: {br_lr} ====================")

    (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_error, max_bellman_errors, _), _, _, exploitabilities = exploitability_minimization(economy_linear, eqm_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit=True)


    data_cumul_regrets_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = cumul_regrets
    data_total_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = total_first_order_violations
    data_avg_excess_demand_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = avg_bellman_error
    data_exploitabilities_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = exploitabilities
    data_max_bellman_errors_linear_gap[f"Eqm lr: {eqm_lr}, Br lr: {br_lr}"] = max_bellman_errors

# ===== CELL 124 =====
plot_loss_dict(data_cumul_regrets_linear_gap, "Cumulative Regret")
plot_loss_dict(data_total_first_order_violations_linear_gap, "Total First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_gap, " Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_gap, "First-Order Consumer Violation")
plot_loss_dict(data_avg_bellman_error_linear_gap, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_gap, "Exploitabilities")

# ===== CELL 126 =====
# Initialize training parameters
eqm_lr_sweep = [2.5e-5]
exp_lr=1e-4
balance_constant_sweep = [0.5]

num_samples = 100
num_epochs = 1000
num_epochs_exp = 800
num_episodes = 30
print_iter = 200




data_total_first_order_violations_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_avg_excess_demand_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_consumer_first_order_violations_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_avg_bellman_error_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
data_exploitabilities_linear_npm = {f"Eqm lr: {eqm_lr}, Balance: {balance_const}": [] for eqm_lr, balance_const in product(eqm_lr_sweep, balance_constant_sweep)}
for eqm_lr, balance_const  in product(eqm_lr_sweep, balance_constant_sweep):
    print(f"==================== Eqm lr: {eqm_lr}, Balance: {balance_const} ====================")

    (total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors), _, exploitabilities = neural_projection_method(economy_linear, eqm_lr, exp_lr, balance_const, num_epochs, num_epochs_exp, num_samples, num_episodes, print_iter = print_iter, compute_exploit = False)


    data_total_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = total_first_order_violations
    data_avg_excess_demand_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = avg_excess_demands
    data_consumer_first_order_violations_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = consumer_first_order_violations
    data_avg_bellman_error_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = avg_bellman_errors
    data_exploitabilities_linear_npm[f"Eqm lr: {eqm_lr}, Balance: {balance_const}"] = exploitabilities

# ===== CELL 127 =====
plot_loss_dict(data_total_first_order_violations_linear_npm, "First-Order Violation")
plot_loss_dict(data_avg_excess_demand_linear_npm, "Average Excess Demand")
plot_loss_dict(data_consumer_first_order_violations_linear_npm, "Consumer First-Order Violation")
plot_loss_dict(data_avg_bellman_error_linear_npm, "Average Bellman Error")
plot_loss_dict(data_exploitabilities_linear_npm, "Exploitabilities")

# ===== CELL 129 =====
import time

# ===== CELL 130 =====
# Initialize training parameters
num_samples_gap = 100
num_samples_npm = 10
num_epochs = 2000 #2000
num_epochs_exp = 1000 #1000
num_episodes = 30
gap_lr = 1.5e-6
br_lr = 1e-5
npm_lr = 5e-5
exp_lr = 7.5e-4
balance_constant = 0.5
print_iter = 200

start_time = time.time()
(data_cumul_regrets_linear_gap, data_total_first_order_violations_linear_gap, data_avg_excess_demand_linear_gap, data_consumer_first_order_violations_linear_gap, data_avg_bellman_error_linear_gap, data_max_bellman_errors_linear_gap, _), _, _, exploitabilities_gap = exploitability_minimization(economy_linear, gap_lr, br_lr, exp_lr, num_epochs, num_epochs_exp, num_samples_gap, num_episodes, print_iter = print_iter, compute_exploit = True)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
data_runtime_gap = end_time - start_time

# start_time = time.time()
# (data_total_first_order_violations_linear_npm, data_avg_excess_demand_linear_npm, data_consumer_first_order_violations_linear_npm, data_avg_bellman_error_linear_npm, data_max_bellman_errors_linear_npm), _, exploitabilities_npm  = neural_projection_method(economy_linear, npm_lr, exp_lr, balance_constant, num_epochs, num_epochs_exp, num_samples_npm, num_episodes, print_iter = print_iter, compute_exploit=True)
# end_time = time.time()
# print(f"Time taken: {end_time - start_time} seconds")
# data_runtime_npm = end_time - start_time

# data_linear = {"Total First Order Violation":       {"GAP": data_total_first_order_violations_linear_gap,
#                                                      "NPM": data_total_first_order_violations_linear_npm},
#                 "Excess Demand Violation":          {"GAP": data_avg_excess_demand_linear_gap,
#                                                      "NPM": data_avg_excess_demand_linear_npm},
#                 "Consumer First-Order Violation":   {"GAP": data_consumer_first_order_violations_linear_gap,
#                                                      "NPM": data_consumer_first_order_violations_linear_npm},
#                 "Avg Bellman Error":                {"GAP": data_avg_bellman_error_linear_gap,
#                                                   "NPM": data_avg_bellman_error_linear_npm},
#                "Exploitability":                   {"GAP": exploitabilities_gap,
#                                                      "NPM": exploitabilities_npm},
#                "Max Bellman Error":                {"GAP": data_max_bellman_errors_linear_gap,
#                                                      "NPM": data_max_bellman_errors_linear_npm},
#                "Runtime":                          {"GAP": data_runtime_gap,
#                                                      "NPM": data_runtime_npm}
#                }

data_linear_exp5 = {"Total First Order Violation":       data_total_first_order_violations_linear_gap,
                "Excess Demand Violation":          data_avg_excess_demand_linear_gap,
                "Consumer First-Order Violation":   data_consumer_first_order_violations_linear_gap,
                "Avg Bellman Error":                data_avg_bellman_error_linear_gap,
               "Exploitability":                   exploitabilities_gap,
               "Max Bellman Error":                data_max_bellman_errors_linear_gap,
               }

# print(f"time taken: GAP: {data_runtime_gap}, NPM: {data_runtime_npm}")
folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# Save the dictionaries as files inside the folder
data_linear_file = os.path.join(folder_name, "exp5_linear.pkl")

# Save the dictionaries as files
with open(data_linear_file, "wb") as f:
    pickle.dump(data_linear_exp5, f)

# ===== CELL 131 =====
plot_loss_dict(data_linear_exp5, "Linear Economy")

# ===== CELL 132 =====
# plot_loss_overlay_dict(data_linear, "Linear Economy")
max_bellman_errors = {"Max Bellman Error": data_linear["Max Bellman Error"]}
plot_loss_overlay_dict(max_bellman_errors, 200, "Linear Economy")
# gap_lr = 1e-5
# br_lr = 1e-5
# npm_lr = 1e-4
# exp_lr = 5e-5

# ===== CELL 134 =====
num_samples_normal = 20
prng = hk.PRNGSequence(SEED)

num_samples = 10
num_epochs_exp = 1000
num_episodes = 30
# gap_lr = 1e-5
# br_lr = 1e-5
# npm_lr = 1e-4
exp_lr = 7.5e-4
print_iter = 200

excess_demand_violations = []
consumer_first_order_violations = []
total_first_order_violations = []
avg_bellman_errors = []
max_bellman_errors = []
exploitabilities = []
economy = economy_linear

for i in range(num_samples_normal):
    print(f"----------------------------------------Sample {i}-----------------------------------------")
    eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
    eqm_params = eqm_network.init(next(prng), economy_linear.get_initial_state(next(prng)), economy_linear)
    eqm_generator = Policy(eqm_network, eqm_params)
    eqm_policy = lambda s: eqm_generator(s, economy)

    excess_demand_violation = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    consumer_first_order_violation = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    total_first_order_loss = excess_demand_violation + consumer_first_order_violation #type: ignore
    avg_bellman_error, max_bellman_error = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, next(prng)) # type: ignore
    exploitability, br_policy = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, print_iter=print_iter)
    if not (jnp.isnan(jnp.array(excess_demand_violation)) or jnp.isnan(jnp.array(consumer_first_order_violation)) or jnp.isnan(jnp.array(avg_bellman_error)) or jnp.isnan(jnp.array(exploitability[-1]))):
      print(excess_demand_violation)
      print(consumer_first_order_violation)
      print(avg_bellman_error)
      print(max_bellman_error)
      print("There is no nan! Store it.")
      excess_demand_violations.append(excess_demand_violation)
      consumer_first_order_violations.append(consumer_first_order_violation)
      total_first_order_violations.append(total_first_order_loss)
      avg_bellman_errors.append(avg_bellman_error)
      max_bellman_errors.append(max_bellman_error)
      exploitabilities.append(exploitability[-1])



# ===== CELL 135 =====
avg_excess_demand_violation = np.mean(excess_demand_violations)
avg_consumer_first_order_violation = np.mean(consumer_first_order_violations)
avg_total_first_order_loss = np.mean(total_first_order_loss)
avg_avg_bellman_error = np.mean(np.clip(avg_bellman_errors, a_min=1e-20, a_max=1e6))
avg_max_bellman_error = np.mean(np.clip(max_bellman_errors, a_min=1e-20, a_max=1e6))
avg_exploitability = np.mean(np.clip(exploitabilities, a_min=1e-20, a_max=1e6))

normal_data_linear_stochastic = {"Total First Order Violation":      total_first_order_loss,
                   "Excess Demand Violation":          excess_demand_violations,
                   "Consumer First-Order Violation":   consumer_first_order_violations,
                   "Avg Bellman Error":                avg_bellman_errors,
                    "Max Bellman Error":                max_bellman_errors,
                   "Exploitability":                   exploitabilities}

avg_data_linear_stochastic = {"Total First Order Violation":      avg_total_first_order_loss,
                   "Excess Demand Violation":          avg_excess_demand_violation,
                   "Consumer First-Order Violation":   avg_consumer_first_order_violation,
                   "Avg Bellman Error":                avg_avg_bellman_error,
                  "Max Bellman Error":                avg_max_bellman_error,
                   "Exploitability":                   avg_exploitability}

folder_name = "data"
os.makedirs(folder_name, exist_ok=True)

# Save the dictionaries as files inside the folder
avg_data_linear_file = os.path.join(folder_name, "avg_data_linear_exp5.pkl")
normal_data_linear_file = os.path.join(folder_name, "normal_data_linear_exp5.pkl")

# Save the dictionaries as files
with open(avg_data_linear_file, "wb") as f:
    pickle.dump(avg_data_linear_stochastic, f)
with open(normal_data_linear_file, "wb") as f:
    pickle.dump(normal_data_linear_stochastic, f)



# ===== CELL 136 =====
# prompt: Normalize each data entry in data_linear by the average value in avg_data_linear

import pickle
import numpy as np # Import numpy for array operations if needed

# Load the data
with open("data/exp5_linear.pkl", "rb") as f:
    data_linear = pickle.load(f)

# Load the average data
with open("data/avg_data_linear_exp5.pkl", "rb") as f:
    avg_data_linear = pickle.load(f)

# Normalize the data
normalized_data_linear = {}
for key, value_list in data_linear.items(): # Renamed 'value' to 'value_list' for clarity
    if key == "Runtime" or key == "Eqm Policy Params": # Added 'Eqm Policy Params' to skip list
       continue
    # Iterate through the list of JAX Arrays and divide each by the average scalar
    normalized_data_linear[key] = [arr / avg_data_linear[key] for arr in value_list]


print(data_linear["Exploitability"])
print(normalized_data_linear["Exploitability"])
print(normalized_data_linear.keys())

# ===== CELL 137 =====
print_iter = 200
plot_loss_dict(normalized_data_linear, print_iter, "Linear Economy")
three_normalized_data_linear = {"Total First Order Violation":      normalized_data_linear["Total First Order Violation"],
                   "Avg Bellman Error":                normalized_data_linear["Avg Bellman Error"],
                   "Exploitability":                  normalized_data_linear["Exploitability"]}
plot_loss_dict(three_normalized_data_linear, print_iter, "Linear Economy")

# ===== CELL 138 =====
three_normalized_data_linear = {"Total First Order Violation":      normalized_data_linear["Total First Order Violation"],
                   "Avg Bellman Error":                normalized_data_linear["Avg Bellman Error"],
                   "Exploitability":                  normalized_data_linear["Exploitability"]}

one_normalized_data_linear = {"Exploitability":                  normalized_data_linear["Exploitability"]}


# ===== CELL 139 =====
print_iter = 200
plot_loss_overlay_dict(three_normalized_data_linear, print_iter, "Linear Economy")
plot_loss_overlay_dict(one_normalized_data_linear, print_iter, "Linear Economy")
