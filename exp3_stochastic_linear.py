"""Clean Exp 3 pipeline extracted from the legacy notebook.

This module keeps the active stochastic linear economy setup used in Exp 3,
while organizing the experiment into reusable functions for economy construction,
training, normalization, persistence, and plotting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, NamedTuple, Tuple
import functools
import pickle
import time

import haiku as hk
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import struct

SEED = 42
ZERO_CLIP_MIN = 1e-4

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

# Set Pylance to ignore jnp.ndarray errors
# pyright: reportPrivateImportUsage = none

@struct.dataclass
class UtilityFunction:
    utility_type: str = struct.field(pytree_node=False)

    def __call__(self, consumption: jnp.ndarray, consumer_type: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        def get_ces_utility(consumption, valuation, rho):
            rho = rho.reshape(-1, 1)
            return jnp.sum(jnp.power(jnp.power(consumption, rho) * valuation, (1 / rho)), axis=1).clip(ZERO_CLIP_MIN)

        def get_linear_utility(consumption, valuation):
            return jnp.sum(consumption * valuation, axis=1).clip(ZERO_CLIP_MIN)

        def get_cd_utility(consumption, valuation):
            normalized_vals = valuation / jnp.sum(valuation, keepdims=True)
            return jnp.prod(jnp.power(consumption, normalized_vals), axis=1).clip(ZERO_CLIP_MIN)

        def get_leontief_utility(consumption, valuation):
            return jnp.min(consumption / valuation, axis=1).clip(ZERO_CLIP_MIN)

        get_utils = {
            'CES': get_ces_utility,
            'linear': get_linear_utility,
            'Cobb-Douglas': get_cd_utility,
            'Leontief': get_leontief_utility,
        }
        return get_utils[self.utility_type](consumption, **consumer_type)


@struct.dataclass
class SpotMarket:
    consumer_endow: jnp.ndarray
    consumer_type: Dict[str, jnp.ndarray]


@struct.dataclass
class State:
    world_state: jnp.ndarray
    spot_market: SpotMarket

    def replace_state(self, new_world_state, **new_spot_market_params):
        new_spot_market = self.spot_market.replace(**new_spot_market_params)  # type: ignore[arg-type]
        return self.replace(world_state=new_world_state, spot_market=new_spot_market)  # type: ignore[arg-type]

    def replace_world_state(self, new_world_state):
        return self.replace(world_state=new_world_state)  # type: ignore[arg-type]

    def replace_spot_market(self, **new_spot_market_params):
        new_spot_market = self.spot_market.replace(**new_spot_market_params)  # type: ignore[arg-type]
        return self.replace(spot_market=new_spot_market)  # type: ignore[arg-type]


@struct.dataclass
class MarkovEconomy:
    num_consumers: int = struct.field(pytree_node=False)
    num_commods: int = struct.field(pytree_node=False)
    num_assets: int = struct.field(pytree_node=False)
    num_world_states: int = struct.field(pytree_node=False)
    util: UtilityFunction = struct.field(pytree_node=False)
    asset_return: jnp.ndarray
    transition_function: Callable[['MarkovEconomy', State, jnp.ndarray, jnp.ndarray, jax.Array], State] = struct.field(pytree_node=False)
    discount: float = struct.field(pytree_node=False)
    init_state_function: Callable[['MarkovEconomy', jax.Array], State] = struct.field(pytree_node=False)
    consumer_endow_range: Tuple[float, float] = struct.field(pytree_node=False)
    consumer_type_range: Tuple[float, float] = struct.field(pytree_node=False)
    asset_return_range: Tuple[float, float] = struct.field(pytree_node=False)
    commod_price_space_sum: float = struct.field(pytree_node=False)
    asset_price_range: Tuple[float, float] = struct.field(pytree_node=False)
    portfolio_range: Tuple[float, float] = struct.field(pytree_node=False)

    @property
    def commod_price_sum_space(self) -> float:
        return self.commod_price_space_sum

    def get_next_state(self, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.Array) -> State:
        new_state = self.transition_function(self, state, consumption, portfolio, key)
        new_world_state = new_state.world_state
        new_spot_market = new_state.spot_market
        asset_payout = portfolio @ self.asset_return[new_world_state]
        new_endow = new_spot_market.consumer_endow + asset_payout
        new_endow = jnp.clip(new_endow, a_min=1e-4, a_max=50.0 * self.consumer_endow_range[1])
        return state.replace_state(new_world_state, consumer_endow=new_endow, consumer_type=new_spot_market.consumer_type)

    def get_initial_state(self, key: jax.Array) -> State:
        return self.init_state_function(self, key)


@struct.dataclass
class Policy:
    network: hk.Transformed = struct.field(pytree_node=False)
    params: hk.Params

    def __call__(self, state: State, *args) -> jnp.ndarray:
        return self.network.apply(self.params, state, *args)


@struct.dataclass
class Episode:
    state: State
    commod_price: jnp.ndarray
    asset_price: jnp.ndarray
    consumption: jnp.ndarray
    portfolio: jnp.ndarray
    rewards: jnp.ndarray = struct.field(default_factory=jnp.ndarray)

    def get_transition(self, t):
        return jax.tree_util.tree_map(lambda x: x[t], self)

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
        key_states, key_rollouts = jax.random.split(key)
        init_state_samples = EconomySimulator.sample_init_state(economy, num_samples, key_states)
        rollout_keys = jax.random.split(key_rollouts, num_samples)
        enumerated_sample_state_value = lambda s, k: EconomySimulator.sample_state_value(economy, s, policy_profile, num_episodes, k)
        state_value_samples = jax.vmap(enumerated_sample_state_value)(init_state_samples, rollout_keys)
        return jnp.mean(state_value_samples, axis=0)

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

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "br_policy_profile", "num_samples", "num_episodes"])
    def estimate_state_cumulative_regret(economy: MarkovEconomy, state: State, policy_profile: Callable[[State], Tuple], br_policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        num_consumers = economy.num_consumers

        consumers_br_seller_policy_profile = lambda s: policy_profile(s)[:2] + br_policy_profile(s)[2:]
        seller_br_consumers_policy_profile = lambda s: br_policy_profile(s)[:2] + policy_profile(s)[2:]

        consumers_br_payoff = EconomySimulator.estimate_state_value(economy, state, consumers_br_seller_policy_profile, num_samples, num_episodes, key)[:num_consumers]
        sellers_br_payoff = EconomySimulator.estimate_state_value(economy, state, seller_br_consumers_policy_profile, num_samples, num_episodes, key)[num_consumers:]

        payoff = EconomySimulator.estimate_state_value(economy, state, policy_profile, num_samples, num_episodes, key)
        consumers_payoff = payoff[:num_consumers]
        sellers_payoff = payoff[num_consumers:]

        consumers_cumul_regret = jnp.sum(consumers_br_payoff - consumers_payoff).squeeze()
        seller_cumul_regret = (sellers_br_payoff - sellers_payoff).squeeze()

        return consumers_cumul_regret + seller_cumul_regret

    @staticmethod
    @functools.partial(jax.jit, static_argnames=["policy_profile", "br_policy_profile", "num_samples", "num_episodes"])
    def estimate_cumulative_regret(economy: MarkovEconomy, policy_profile: Callable[[State], Tuple], br_policy_profile: Callable[[State], Tuple], num_samples: int, num_episodes: int, key: jax.random.PRNGKey):
        key1, key2, key3 = jax.random.split(key, 3)
        num_consumers = economy.num_consumers

        consumers_br_seller_policy_profile = lambda s: policy_profile(s)[:2] + br_policy_profile(s)[2:]
        seller_br_consumers_policy_profile = lambda s: br_policy_profile(s)[:2] + policy_profile(s)[2:]

        consumers_br_payoff = EconomySimulator.estimate_payoff(economy, consumers_br_seller_policy_profile, num_samples, num_episodes, key1)[:num_consumers]
        sellers_br_payoff = EconomySimulator.estimate_payoff(economy, seller_br_consumers_policy_profile, num_samples, num_episodes, key2)[num_consumers:]

        payoff = EconomySimulator.estimate_payoff(economy, policy_profile, num_samples, num_episodes, key3)
        consumers_payoff = payoff[:num_consumers]
        sellers_payoff = payoff[num_consumers:]

        consumers_cumul_regret = jnp.sum(consumers_br_payoff - consumers_payoff).squeeze()
        seller_cumul_regret = (sellers_br_payoff - sellers_payoff).squeeze()

        return consumers_cumul_regret + seller_cumul_regret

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

DEFAULT_EXP3_FINAL_CONFIG = {
    'num_samples_gap': 100,
    'num_samples_npm': 10,
    'num_epochs': 2000,
    'num_epochs_exp': 1000,
    'num_episodes': 30,
    'gap_lr': 1e-5,
    'br_lr': 1e-5,
    'npm_lr': 5e-5,
    'exp_lr': 7.5e-4,
    'balance_constant': 0.5,
    'print_iter': 200,
}

DEFAULT_EXP3_BASELINE_CONFIG = {
    'num_random_policies': 50,
    'num_samples': 10,
    'num_epochs_exp': 1000,
    'num_episodes': 30,
    'exp_lr': 7.5e-4,
    'print_iter': 200,
}


def build_exp3_linear_economy(seed: int = SEED) -> MarkovEconomy:
    key = jax.random.PRNGKey(seed)

    max_supply = 1.0
    commod_price_sum_space = 10.0
    num_consumers = 10
    num_commods = 10
    num_assets = 1
    num_world_states = 5
    discount = 0.9

    consumer_endow_range = (0.1 * max_supply / num_consumers, max_supply / num_consumers)
    consumer_type_range = (1.0, 5.0)
    asset_return_range = (0.5, 1.1)
    asset_price_range = (ZERO_CLIP_MIN, max_supply)
    portfolio_range = (-commod_price_sum_space, commod_price_sum_space)

    asset_return = jax.random.uniform(
        key,
        shape=(num_world_states, num_assets, num_commods),
        minval=asset_return_range[0],
        maxval=asset_return_range[1],
    )
    world_state_probs = (1 / num_world_states) * jnp.ones(num_world_states)
    income_rate = jnp.ones(num_consumers * num_commods).reshape(num_consumers, num_commods) / (num_consumers * num_commods) * 0.2

    @jax.jit
    def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.Array) -> State:
        key_world, key_endow = jax.random.split(key)
        consumer_type = state.spot_market.consumer_type
        next_world_state = jax.random.choice(key_world, jnp.arange(economy.num_world_states), p=world_state_probs)
        next_consumer_endow = income_rate + jax.random.uniform(
            key_endow,
            shape=(economy.num_consumers, economy.num_commods),
            minval=economy.consumer_endow_range[0],
            maxval=economy.consumer_endow_range[1],
        )
        next_consumer_endow = jnp.clip(next_consumer_endow, economy.consumer_endow_range[0], economy.consumer_endow_range[1])
        next_consumer_type = jax.tree_util.tree_map(
            lambda x: jnp.clip(x, economy.consumer_type_range[0], economy.consumer_type_range[1]),
            consumer_type,
        )
        return state.replace_state(next_world_state, consumer_endow=next_consumer_endow, consumer_type=next_consumer_type)

    @jax.jit
    def init_state_function(economy: MarkovEconomy, key: jax.Array) -> State:
        key_endow, key_type = jax.random.split(key)
        init_world_state = jnp.array(0)
        init_consumer_endow = jax.random.uniform(
            key_endow,
            shape=(economy.num_consumers, economy.num_commods),
            minval=economy.consumer_endow_range[0],
            maxval=economy.consumer_endow_range[1],
        )
        init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis=0, keepdims=True)
        init_consumer_valuation = jax.random.uniform(
            key_type,
            shape=(economy.num_consumers, economy.num_commods),
            minval=economy.consumer_type_range[0],
            maxval=economy.consumer_type_range[1],
        )
        return State(init_world_state, SpotMarket(init_consumer_endow, {'valuation': init_consumer_valuation}))

    return MarkovEconomy(
        num_consumers=num_consumers,
        num_commods=num_commods,
        num_assets=num_assets,
        num_world_states=num_world_states,
        util=UtilityFunction('linear'),
        asset_return=asset_return,
        transition_function=transition_function,
        discount=discount,
        init_state_function=init_state_function,
        consumer_endow_range=consumer_endow_range,
        consumer_type_range=consumer_type_range,
        asset_return_range=asset_return_range,
        commod_price_space_sum=commod_price_sum_space,
        asset_price_range=asset_price_range,
        portfolio_range=portfolio_range,
    )


def describe_economy(economy: MarkovEconomy) -> Dict[str, Any]:
    return {
        'num_consumers': economy.num_consumers,
        'num_commodities': economy.num_commods,
        'num_assets': economy.num_assets,
        'num_world_states': economy.num_world_states,
        'discount': economy.discount,
        'consumer_endow_range': economy.consumer_endow_range,
        'consumer_type_range': economy.consumer_type_range,
        'asset_return_range': economy.asset_return_range,
        'price_simplex_sum': economy.commod_price_space_sum,
        'portfolio_range': economy.portfolio_range,
    }


def run_gapnet_experiment(economy: MarkovEconomy, *, gap_lr: float, br_lr: float, exp_lr: float, num_epochs: int, num_epochs_exp: int, num_samples: int, num_episodes: int, print_iter: int) -> Dict[str, Any]:
    start_time = time.time()
    histories, _, _, exploitabilities = exploitability_minimization(
        economy,
        gap_lr,
        br_lr,
        exp_lr,
        num_epochs,
        num_epochs_exp,
        num_samples,
        num_episodes,
        print_iter=print_iter,
        compute_exploit=True,
    )
    runtime = time.time() - start_time
    cumulative_regret, total_fov, excess_demand, consumer_fov, avg_bellman, max_bellman, eqm_params_history = histories
    return {
        'method': 'GAP',
        'runtime_seconds': runtime,
        'training_history': {
            'Cumulative Regret': cumulative_regret,
            'Total First Order Violation': total_fov,
            'Excess Demand Violation': excess_demand,
            'Consumer First-Order Violation': consumer_fov,
            'Avg Bellman Error': avg_bellman,
            'Max Bellman Error': max_bellman,
            'Exploitability': exploitabilities,
        },
        'eqm_params_history': eqm_params_history,
    }


def run_npm_experiment(economy: MarkovEconomy, *, npm_lr: float, exp_lr: float, balance_constant: float, num_epochs: int, num_epochs_exp: int, num_samples: int, num_episodes: int, print_iter: int) -> Dict[str, Any]:
    start_time = time.time()
    histories, _, exploitabilities = neural_projection_method(
        economy,
        npm_lr,
        exp_lr,
        balance_constant,
        num_epochs,
        num_epochs_exp,
        num_samples,
        num_episodes,
        print_iter=print_iter,
        compute_exploit=True,
    )
    runtime = time.time() - start_time
    total_fov, excess_demand, consumer_fov, avg_bellman, max_bellman = histories
    return {
        'method': 'NPM',
        'runtime_seconds': runtime,
        'training_history': {
            'Total First Order Violation': total_fov,
            'Excess Demand Violation': excess_demand,
            'Consumer First-Order Violation': consumer_fov,
            'Avg Bellman Error': avg_bellman,
            'Max Bellman Error': max_bellman,
            'Exploitability': exploitabilities,
        },
    }


def build_comparison_view(gap_result: Mapping[str, Any], npm_result: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        'Total First Order Violation': {'GAP': gap_result['training_history']['Total First Order Violation'], 'NPM': npm_result['training_history']['Total First Order Violation']},
        'Excess Demand Violation': {'GAP': gap_result['training_history']['Excess Demand Violation'], 'NPM': npm_result['training_history']['Excess Demand Violation']},
        'Consumer First-Order Violation': {'GAP': gap_result['training_history']['Consumer First-Order Violation'], 'NPM': npm_result['training_history']['Consumer First-Order Violation']},
        'Avg Bellman Error': {'GAP': gap_result['training_history']['Avg Bellman Error'], 'NPM': npm_result['training_history']['Avg Bellman Error']},
        'Exploitability': {'GAP': gap_result['training_history']['Exploitability'], 'NPM': npm_result['training_history']['Exploitability']},
        'Max Bellman Error': {'GAP': gap_result['training_history']['Max Bellman Error'], 'NPM': npm_result['training_history']['Max Bellman Error']},
        'Runtime': {'GAP': gap_result['runtime_seconds'], 'NPM': npm_result['runtime_seconds']},
    }


def run_exp3_final_experiment(economy: MarkovEconomy | None = None, config: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    config = dict(DEFAULT_EXP3_FINAL_CONFIG if config is None else config)
    economy = build_exp3_linear_economy() if economy is None else economy
    gap_result = run_gapnet_experiment(
        economy,
        gap_lr=config['gap_lr'],
        br_lr=config['br_lr'],
        exp_lr=config['exp_lr'],
        num_epochs=config['num_epochs'],
        num_epochs_exp=config['num_epochs_exp'],
        num_samples=config['num_samples_gap'],
        num_episodes=config['num_episodes'],
        print_iter=config['print_iter'],
    )
    npm_result = run_npm_experiment(
        economy,
        npm_lr=config['npm_lr'],
        exp_lr=config['exp_lr'],
        balance_constant=config['balance_constant'],
        num_epochs=config['num_epochs'],
        num_epochs_exp=config['num_epochs_exp'],
        num_samples=config['num_samples_npm'],
        num_episodes=config['num_episodes'],
        print_iter=config['print_iter'],
    )
    return {
        'paper_alignment': {
            'setting': 'Exp 3 stochastic linear economy',
            'paper_defaults': {'num_consumers': 10, 'num_commodities': 10, 'num_assets': 1, 'num_world_states': 5, 'horizon': config['num_episodes']},
        },
        'economy_spec': describe_economy(economy),
        'config': config,
        'gap': gap_result,
        'npm': npm_result,
        'comparison': build_comparison_view(gap_result, npm_result),
    }


def sample_random_policy_baseline(economy: MarkovEconomy | None = None, config: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    economy = build_exp3_linear_economy() if economy is None else economy
    config = dict(DEFAULT_EXP3_BASELINE_CONFIG if config is None else config)
    prng = hk.PRNGSequence(SEED)
    metrics = {
        'Total First Order Violation': [],
        'Excess Demand Violation': [],
        'Consumer First-Order Violation': [],
        'Avg Bellman Error': [],
        'Max Bellman Error': [],
        'Exploitability': [],
    }
    for sample_idx in range(config['num_random_policies']):
        print(f"Sampling random policy {sample_idx + 1}/{config['num_random_policies']}")
        eqm_network = hk.without_apply_rng(hk.transform(_eqm_network))
        eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)
        eqm_policy = lambda s, params=eqm_params: Policy(eqm_network, params)(s, economy)
        excess_demand = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, config['num_samples'], config['num_episodes'], next(prng))
        consumer_fov = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, config['num_samples'], config['num_episodes'], next(prng))
        total_fov = excess_demand + consumer_fov
        avg_bellman, max_bellman = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, config['num_samples'], config['num_episodes'], next(prng))
        exploitability_history, _ = compute_exploitability(
            economy,
            eqm_params,
            config['exp_lr'],
            config['num_epochs_exp'],
            config['num_samples'],
            config['num_episodes'],
            print_iter=config['print_iter'],
        )
        final_exploitability = exploitability_history[-1] if exploitability_history else np.nan
        sample_values = {
            'Total First Order Violation': total_fov,
            'Excess Demand Violation': excess_demand,
            'Consumer First-Order Violation': consumer_fov,
            'Avg Bellman Error': avg_bellman,
            'Max Bellman Error': max_bellman,
            'Exploitability': final_exploitability,
        }
        if any(bool(jnp.isnan(jnp.asarray(value))) for value in sample_values.values()):
            continue
        for metric_name, metric_value in sample_values.items():
            metrics[metric_name].append(metric_value)
    averages = {
        metric_name: float(np.mean(np.clip(np.asarray(values, dtype=float), a_min=1e-20, a_max=1e6)))
        for metric_name, values in metrics.items()
        if len(values) > 0
    }
    return {'config': config, 'samples': metrics, 'averages': averages, 'num_valid_samples': len(metrics['Exploitability'])}


def normalize_comparison(comparison: Mapping[str, Mapping[str, Any]], baseline_averages: Mapping[str, float]) -> Dict[str, Dict[str, np.ndarray]]:
    normalized: Dict[str, Dict[str, np.ndarray]] = {}
    for metric_name, method_values in comparison.items():
        if metric_name == 'Runtime':
            continue
        normalized[metric_name] = {}
        denominator = baseline_averages[metric_name]
        for method_name, values in method_values.items():
            normalized[metric_name][method_name] = np.asarray(values, dtype=float) / denominator
    return normalized


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        pickle.dump(obj, handle)
    return path


def save_exp3_artifacts(output_dir: str | Path, *, final_results: Mapping[str, Any], baseline: Mapping[str, Any] | None = None, normalized: Mapping[str, Any] | None = None) -> Dict[str, Path]:
    output_dir = ensure_dir(output_dir)
    saved = {'final_results': save_pickle(final_results, output_dir / 'final_results.pkl')}
    if baseline is not None:
        saved['baseline'] = save_pickle(baseline, output_dir / 'baseline.pkl')
    if normalized is not None:
        saved['normalized'] = save_pickle(normalized, output_dir / 'normalized.pkl')
    return saved


def plot_selected_metrics(losses: Mapping[str, Mapping[str, Any]], *, print_iter: int, title: str = '') -> None:
    plot_loss_overlay_dict(dict(losses), print_iter, title)





