from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Tuple
import pickle
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax

from exp3_stochastic_linear import (
    SEED,
    ZERO_CLIP_MIN,
    LinearLayer,
    UtilityFunction,
    SpotMarket,
    State,
    MarkovEconomy,
    Policy,
    EconomySimulator,
    init_optimiser,
    plot_loss_overlay_dict,
)

NETWORK_SIZE = 20

DEFAULT_MAIN_CONFIG = {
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
    'warmup_lr_multiplier': 5.0,
    'warmup_epochs': 400,
    'print_iter': 200,
}

DEFAULT_BASELINE_CONFIG = {
    'num_random_policies': 50,
    'num_samples': 10,
    'num_epochs_exp': 1000,
    'num_episodes': 30,
    'exp_lr': 7.5e-4,
    'print_iter': 200,
}

DEFAULT_BEHAVIOR_CONFIG = {'num_traj_samples': 20, 'num_episodes': 30}


NO_CONTROL_ASSET_MULTIPLIER = 2.0
CONTROLLED_ASSET_MULTIPLIER = 0.02

TUNED_CONTROLLED_GAP_CONFIG = {
    'num_samples_gap': 8,
    'num_samples_npm': 10,
    'num_epochs': 100,
    'num_epochs_exp': 25,
    'num_episodes': 10,
    'gap_lr': 2e-5,
    'br_lr': 1e-5,
    'npm_lr': 5e-5,
    'exp_lr': 7.5e-4,
    'balance_constant': 0.5,
    'warmup_lr_multiplier': 2.0,
    'warmup_epochs': 200,
    'print_iter': 10,
}

CONVERGENCE_GAP_CONFIG = {
    'num_samples_gap': 12,
    'num_samples_npm': 10,
    'num_epochs': 180,
    'num_epochs_exp': 80,
    'num_episodes': 8,
    'gap_lr': 7e-5,
    'br_lr': 5e-6,
    'npm_lr': 5e-5,
    'exp_lr': 7.5e-4,
    'balance_constant': 0.5,
    'warmup_lr_multiplier': 1.5,
    'warmup_epochs': 50,
    'print_iter': 30,
}


def _common_policy_features(state: State, economy: MarkovEconomy):
    num_consumers = economy.num_consumers
    world_state = state.world_state
    asset_return = economy.asset_return[world_state]
    consumer_endow = state.spot_market.consumer_endow
    consumer_type = state.spot_market.consumer_type
    discount = economy.discount

    consumer_type_latent = LinearLayer(NETWORK_SIZE, jax.nn.relu)(
        jnp.concatenate(list(consumer_type.values()), axis=-1)
    )
    consumer_endow_latent = LinearLayer(NETWORK_SIZE, jax.nn.relu)(consumer_endow)
    assets_latent_flattened = jnp.concatenate([asset_return, world_state, discount], axis=None)
    consumer_assets_latent = LinearLayer(num_consumers * NETWORK_SIZE, jax.nn.relu)(
        assets_latent_flattened
    ).reshape(num_consumers, NETWORK_SIZE)

    consumer_latent = jnp.concatenate(
        [consumer_type_latent, consumer_endow_latent, consumer_assets_latent], axis=-1
    )
    consumer_latent = LinearLayer(NETWORK_SIZE, jax.nn.relu)(consumer_latent)

    price_latent = LinearLayer(NETWORK_SIZE, jax.nn.relu)(jnp.sum(consumer_latent, axis=0))
    commod_price = (
        LinearLayer(economy.num_commods, jax.nn.softmax)(LinearLayer(NETWORK_SIZE, jax.nn.relu)(price_latent))
        * economy.commod_price_space_sum
    )
    asset_price = ZERO_CLIP_MIN + (
        LinearLayer(economy.num_assets, jax.nn.sigmoid)(LinearLayer(NETWORK_SIZE, jax.nn.relu)(price_latent))
        * (economy.asset_price_range[1] - ZERO_CLIP_MIN)
    )

    market_state = jnp.concatenate(
        [
            consumer_latent,
            jnp.tile(commod_price, [num_consumers, 1]),
            jnp.tile(asset_price, [num_consumers, 1]),
        ],
        axis=-1,
    )
    market_latent = LinearLayer(NETWORK_SIZE, jax.nn.relu)(market_state)
    return consumer_endow, commod_price, asset_price, market_latent


def _portfolio_and_consumption(
    consumer_endow: jnp.ndarray,
    commod_price: jnp.ndarray,
    asset_price: jnp.ndarray,
    market_latent: jnp.ndarray,
    asset_multiplier: float,
    apply_centering: bool,
):
    endow_value = consumer_endow @ commod_price
    asset_value_logits = LinearLayer(asset_price.shape[0], activation=lambda x: x)(market_latent)
    asset_value_signal = jnp.tanh(asset_value_logits)
    asset_value = asset_multiplier * endow_value[:, None] * asset_value_signal
    if apply_centering:
        asset_value = asset_value - jnp.mean(asset_value, axis=0, keepdims=True)
    portfolio = asset_value / asset_price[None, :].clip(min=ZERO_CLIP_MIN)

    goods_budget = jax.nn.softplus(endow_value - jnp.sum(asset_value, axis=-1)) + ZERO_CLIP_MIN
    goods_logits = LinearLayer(commod_price.shape[0], activation=lambda x: x)(market_latent)
    goods_shares = jax.nn.softmax(goods_logits, axis=-1)
    consumption = goods_shares * (goods_budget[:, None] / commod_price[None, :].clip(min=ZERO_CLIP_MIN))
    aggregate_supply = jnp.sum(consumer_endow, axis=0)
    aggregate_demand = jnp.sum(consumption, axis=0)
    consumption = consumption * jnp.clip(aggregate_supply / (ZERO_CLIP_MIN + aggregate_demand), a_min=ZERO_CLIP_MIN, a_max=1.0)
    consumption = jnp.clip(consumption, a_min=ZERO_CLIP_MIN, a_max=aggregate_supply)
    return consumption, portfolio


def uncontrolled_eqm_network(state: State, economy: MarkovEconomy):
    consumer_endow, commod_price, asset_price, market_latent = _common_policy_features(state, economy)
    consumption, portfolio = _portfolio_and_consumption(
        consumer_endow,
        commod_price,
        asset_price,
        market_latent,
        asset_multiplier=NO_CONTROL_ASSET_MULTIPLIER,
        apply_centering=False,
    )
    return commod_price, asset_price, consumption, portfolio


def controlled_eqm_network(state: State, economy: MarkovEconomy):
    consumer_endow, commod_price, asset_price, market_latent = _common_policy_features(state, economy)
    consumption, portfolio = _portfolio_and_consumption(
        consumer_endow,
        commod_price,
        asset_price,
        market_latent,
        asset_multiplier=CONTROLLED_ASSET_MULTIPLIER,
        apply_centering=True,
    )
    return commod_price, asset_price, consumption, portfolio


def uncontrolled_br_network(state: State, action_profile, economy: MarkovEconomy):
    commod_price, asset_price, consumption, portfolio = action_profile
    consumer_endow, _, _, market_latent = _common_policy_features(state, economy)
    br_consumption, br_portfolio = _portfolio_and_consumption(
        consumer_endow,
        commod_price,
        asset_price,
        market_latent,
        asset_multiplier=NO_CONTROL_ASSET_MULTIPLIER,
        apply_centering=False,
    )
    excess_commod_demand = jnp.sum(consumption, axis=0) - jnp.sum(consumer_endow, axis=0)
    excess_asset_demand = jnp.sum(portfolio, axis=0)
    br_commod_price = jax.nn.softmax(excess_commod_demand) * economy.commod_price_space_sum
    br_asset_price = ZERO_CLIP_MIN + jax.nn.sigmoid(excess_asset_demand) * (economy.asset_price_range[1] - ZERO_CLIP_MIN)
    return br_commod_price, br_asset_price, br_consumption, br_portfolio


def controlled_br_network(state: State, action_profile, economy: MarkovEconomy):
    commod_price, asset_price, consumption, portfolio = action_profile
    consumer_endow, _, _, market_latent = _common_policy_features(state, economy)
    br_consumption, br_portfolio = _portfolio_and_consumption(
        consumer_endow,
        commod_price,
        asset_price,
        market_latent,
        asset_multiplier=CONTROLLED_ASSET_MULTIPLIER,
        apply_centering=True,
    )
    excess_commod_demand = jnp.sum(consumption, axis=0) - jnp.sum(consumer_endow, axis=0)
    excess_asset_demand = jnp.sum(portfolio, axis=0)
    br_commod_price = jax.nn.softmax(excess_commod_demand) * economy.commod_price_space_sum
    br_asset_price = ZERO_CLIP_MIN + jax.nn.sigmoid(excess_asset_demand) * (economy.asset_price_range[1] - ZERO_CLIP_MIN)
    return br_commod_price, br_asset_price, br_consumption, br_portfolio


NETWORK_FAMILIES = {
    'without_leverage_control': (uncontrolled_eqm_network, uncontrolled_br_network),
    'with_leverage_control': (controlled_eqm_network, controlled_br_network),
}


def get_network_family(use_leverage_control: bool):
    return NETWORK_FAMILIES['with_leverage_control' if use_leverage_control else 'without_leverage_control']


def build_linear_return_economies(seed: int = SEED) -> Dict[str, MarkovEconomy]:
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
    asset_price_range = (ZERO_CLIP_MIN, max_supply)
    portfolio_range = (-commod_price_sum_space, commod_price_sum_space)
    world_state_probs = (1 / num_world_states) * jnp.ones(num_world_states)
    world_quality = jnp.linspace(-1.0, 1.0, num_world_states)
    key, asset_key = jax.random.split(key)
    state_return_level = 1.0 + (-world_quality[:, None, None]) * 0.08
    asset_return = jnp.clip(state_return_level + jax.random.normal(asset_key, shape=(num_world_states, num_assets, num_commods)) * 0.01, a_min=0.9, a_max=1.1)
    asset_return_range = (0.9, 1.1)
    income_rate = jnp.ones(num_consumers * num_commods).reshape(num_consumers, num_commods) / (num_consumers * num_commods) * 1.5
    endow_mid = (consumer_endow_range[0] + consumer_endow_range[1]) / 2.0

    @jax.jit
    def transition_function(economy: MarkovEconomy, state: State, consumption: jnp.ndarray, portfolio: jnp.ndarray, key: jax.Array) -> State:
        key_world, key_noise = jax.random.split(key)
        consumer_endow = state.spot_market.consumer_endow
        consumer_type = state.spot_market.consumer_type
        next_world_state = jax.random.choice(key_world, jnp.arange(economy.num_world_states), p=world_state_probs)
        mean_revert = endow_mid + 0.8 * (consumer_endow - endow_mid)
        shocks = jax.random.normal(key_noise, shape=(num_consumers, num_commods)) * (0.2 * (consumer_endow_range[1] - consumer_endow_range[0]))
        next_consumer_endow = jnp.clip(income_rate + mean_revert + shocks, a_min=consumer_endow_range[0] * 0.5, a_max=consumer_endow_range[1] * 3.0)
        next_consumer_type = jax.tree_util.tree_map(lambda x: jnp.clip(x, consumer_type_range[0], consumer_type_range[1]), consumer_type)
        return state.replace_state(next_world_state, consumer_endow=next_consumer_endow, consumer_type=next_consumer_type)

    @jax.jit
    def init_state_function(economy: MarkovEconomy, key: jax.Array) -> State:
        key_endow, key_type = jax.random.split(key)
        init_consumer_endow = jax.random.uniform(key_endow, shape=(num_consumers, num_commods), minval=consumer_endow_range[0], maxval=consumer_endow_range[1])
        init_consumer_endow = init_consumer_endow / jnp.sum(init_consumer_endow, axis=0, keepdims=True)
        init_consumer_valuation = jax.random.dirichlet(key_type, jnp.ones(num_commods), (num_consumers,))
        return State(jnp.array(0), SpotMarket(init_consumer_endow, {'valuation': init_consumer_valuation}))

    def make_economy(return_scale: float, return_range: Tuple[float, float]) -> MarkovEconomy:
        return MarkovEconomy(num_consumers, num_commods, num_assets, num_world_states, UtilityFunction('linear'), asset_return * return_scale, transition_function, discount, init_state_function, consumer_endow_range, consumer_type_range, return_range, commod_price_sum_space, asset_price_range, portfolio_range)

    return {
        'low_return': make_economy(0.5, (asset_return_range[0] * 0.5, asset_return_range[1] * 0.5)),
        'normal_return': make_economy(1.0, (asset_return_range[0], asset_return_range[1])),
        'high_return': make_economy(2.0, (asset_return_range[0] * 5.0, asset_return_range[1] * 5.0)),
    }



def build_convergence_economy() -> MarkovEconomy:
    num_consumers = 3
    num_commods = 2
    num_assets = 1
    num_world_states = 1
    discount = 0.5
    commod_price_sum_space = 2.0
    equal_endow = 1.0 / num_consumers
    consumer_endow_range = (equal_endow, equal_endow)
    consumer_type_range = (1.0, 1.0)
    asset_price_range = (ZERO_CLIP_MIN, 1.0)
    portfolio_range = (-commod_price_sum_space, commod_price_sum_space)
    asset_return = jnp.ones((num_world_states, num_assets, num_commods))
    constant_endow = jnp.full((num_consumers, num_commods), equal_endow)
    constant_valuation = jnp.ones((num_consumers, num_commods))

    @jax.jit
    def transition_function(
        economy: MarkovEconomy,
        state: State,
        consumption: jnp.ndarray,
        portfolio: jnp.ndarray,
        key: jax.Array,
    ) -> State:
        del economy, consumption, portfolio, key
        return state.replace_state(
            jnp.array(0),
            consumer_endow=constant_endow,
            consumer_type={'valuation': constant_valuation},
        )

    @jax.jit
    def init_state_function(economy: MarkovEconomy, key: jax.Array) -> State:
        del economy, key
        return State(jnp.array(0), SpotMarket(constant_endow, {'valuation': constant_valuation}))

    return MarkovEconomy(
        num_consumers,
        num_commods,
        num_assets,
        num_world_states,
        UtilityFunction('linear'),
        asset_return,
        transition_function,
        discount,
        init_state_function,
        consumer_endow_range,
        consumer_type_range,
        (1.0, 1.0),
        commod_price_sum_space,
        asset_price_range,
        portfolio_range,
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
    }

def compute_exploitability(economy: MarkovEconomy, eqm_params: hk.Params, br_network_lr: float, num_epochs: int, num_samples: int, num_episodes: int, eqm_network_fn: Callable, br_network_fn: Callable, print_iter: int = 1):
    cumul_regrets = []
    prng = hk.PRNGSequence(SEED)
    eqm_network = hk.without_apply_rng(hk.transform(eqm_network_fn))
    br_network = hk.without_apply_rng(hk.transform(br_network_fn))
    br_params = br_network.init(next(prng), economy.get_initial_state(next(prng)), eqm_network.apply(eqm_params, economy.get_initial_state(next(prng)), economy), economy)
    br_optimizer, br_opt_state = init_optimiser(br_network_lr, br_params)

    @jax.jit
    def cumulative_neural_loss(eqm_params: hk.Params, br_params: hk.Params, key: jax.Array):
        eqm_generator = Policy(eqm_network, eqm_params)
        br_discriminator = Policy(br_network, br_params)
        eqm_policy = lambda s: eqm_generator(s, economy)
        br_policy = lambda s: br_discriminator(s, eqm_generator(s, economy), economy)
        return EconomySimulator.estimate_cumulative_regret(economy, eqm_policy, br_policy, num_samples, num_episodes, key)

    @jax.jit
    def update_params(eqm_params, br_params, br_opt_state, key: jax.Array):
        cumul_regret, br_network_grad = jax.value_and_grad(cumulative_neural_loss, argnums=1)(eqm_params, br_params, key)
        br_network_grad = jax.tree_util.tree_map(lambda x: -x, br_network_grad)
        br_updates, br_opt_state = br_optimizer(br_network_grad, br_opt_state, br_params)
        br_params = optax.apply_updates(br_params, br_updates)
        return cumul_regret, br_params, br_opt_state

    for epoch in range(num_epochs):
        if epoch % print_iter == 0:
            cumul_regret = cumulative_neural_loss(eqm_params, br_params, next(prng))
            cumul_regrets.append(cumul_regret)
            print(f'Exploitability epoch {epoch}: {cumul_regret}')
        _, br_params, br_opt_state = update_params(eqm_params, br_params, br_opt_state, next(prng))
    final_cumul_regret = cumulative_neural_loss(eqm_params, br_params, next(prng))
    if (num_epochs == 0) or ((num_epochs - 1) % print_iter != 0):
        cumul_regrets.append(final_cumul_regret)
    print(f'Exploitability final: {final_cumul_regret}')
    return cumul_regrets, Policy(br_network, br_params)


def exploitability_minimization(economy: MarkovEconomy, eqm_network_lr: float, br_network_lr: float, exp_lr: float, num_epochs: int, num_epochs_exp: int, num_samples: int, num_episodes: int, eqm_network_fn: Callable, br_network_fn: Callable, print_iter: int = 1, compute_exploit: bool = False, warmup_lr_multiplier: float = 10.0, warmup_epochs: int = 1000):
    cumul_regrets, avg_excess_demands, consumer_first_order_violations = [], [], []
    total_first_order_violations, avg_bellman_errors, max_bellman_errors = [], [], []
    exploitabilities, eqm_params_hist = [], []
    prng = hk.PRNGSequence(SEED)
    eqm_network = hk.without_apply_rng(hk.transform(eqm_network_fn))
    eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)
    fast_eqm_optimizer, fast_eqm_opt_state = init_optimiser(eqm_network_lr * warmup_lr_multiplier, eqm_params)
    eqm_optimizer, eqm_opt_state = init_optimiser(eqm_network_lr, eqm_params)
    br_network = hk.without_apply_rng(hk.transform(br_network_fn))
    br_params = br_network.init(next(prng), economy.get_initial_state(next(prng)), eqm_network.apply(eqm_params, economy.get_initial_state(next(prng)), economy), economy)
    fast_br_optimizer, fast_br_opt_state = init_optimiser(br_network_lr * warmup_lr_multiplier, br_params)
    br_optimizer, br_opt_state = init_optimiser(br_network_lr, br_params)

    @jax.jit
    def cumulative_neural_loss(eqm_params: hk.Params, br_params: hk.Params, key: jax.Array):
        eqm_generator = Policy(eqm_network, eqm_params)
        br_discriminator = Policy(br_network, br_params)
        eqm_policy = lambda s: eqm_generator(s, economy)
        br_policy = lambda s: br_discriminator(s, eqm_generator(s, economy), economy)
        return EconomySimulator.estimate_cumulative_regret(economy, eqm_policy, br_policy, num_samples, num_episodes, key)

    @jax.jit
    def get_grads(eqm_params: hk.Params, br_params: hk.Params, key: jax.Array):
        cumul_regret, (eqm_grad, br_grad) = jax.value_and_grad(cumulative_neural_loss, argnums=[0, 1])(eqm_params, br_params, key)
        return cumul_regret, eqm_grad, br_grad

    @jax.jit
    def fast_update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, key: jax.Array):
        _, eqm_grad, br_grad = get_grads(eqm_params, br_params, key)
        eqm_updates, eqm_opt_state = fast_eqm_optimizer(eqm_grad, eqm_opt_state, eqm_params)
        br_updates, br_opt_state = fast_br_optimizer(jax.tree_util.tree_map(lambda x: -x, br_grad), br_opt_state, br_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)
        br_params = optax.apply_updates(br_params, br_updates)
        return eqm_params, br_params, eqm_opt_state, br_opt_state

    @jax.jit
    def update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, key: jax.Array):
        _, eqm_grad, br_grad = get_grads(eqm_params, br_params, key)
        eqm_updates, eqm_opt_state = eqm_optimizer(eqm_grad, eqm_opt_state, eqm_params)
        br_updates, br_opt_state = br_optimizer(jax.tree_util.tree_map(lambda x: -x, br_grad), br_opt_state, br_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)
        br_params = optax.apply_updates(br_params, br_updates)
        return eqm_params, br_params, eqm_opt_state, br_opt_state

    for epoch in range(num_epochs):
        if epoch % print_iter == 0:
            eqm_generator = Policy(eqm_network, eqm_params)
            eqm_policy = lambda s: eqm_generator(s, economy)
            cumul_regret = cumulative_neural_loss(eqm_params, br_params, next(prng))
            excess_demand = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng))
            consumer_fov = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng))
            total_fov = excess_demand + consumer_fov
            avg_bellman, max_bellman = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, next(prng))
            cumul_regrets.append(cumul_regret)
            avg_excess_demands.append(excess_demand)
            consumer_first_order_violations.append(consumer_fov)
            total_first_order_violations.append(total_fov)
            avg_bellman_errors.append(avg_bellman)
            max_bellman_errors.append(max_bellman)
            eqm_params_hist.append(eqm_params)
            print(f'GAP epoch {epoch}: regret={cumul_regret}, total_fov={total_fov}, bellman={avg_bellman}')
            if compute_exploit:
                exploits, _ = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, eqm_network_fn, br_network_fn, print_iter=print_iter)
                exploitabilities.append(exploits[-1])
        if epoch < warmup_epochs:
            eqm_params, br_params, eqm_opt_state, br_opt_state = fast_update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, next(prng))
        else:
            eqm_params, br_params, eqm_opt_state, br_opt_state = update_params(eqm_params, br_params, eqm_opt_state, br_opt_state, next(prng))

    return (cumul_regrets, total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors, max_bellman_errors, eqm_params_hist), Policy(eqm_network, eqm_params), Policy(br_network, br_params), exploitabilities


def neural_projection_method(economy: MarkovEconomy, eqm_network_lr: float, exp_lr: float, balance_constant: float, num_epochs: int, num_epochs_exp: int, num_samples: int, num_episodes: int, eqm_network_fn: Callable, br_network_fn: Callable, print_iter: int = 1, compute_exploit: bool = False):
    total_first_order_violations, avg_excess_demands, consumer_first_order_violations = [], [], []
    avg_bellman_errors, max_bellman_errors, exploitabilities = [], [], []
    prng = hk.PRNGSequence(SEED)
    eqm_network = hk.without_apply_rng(hk.transform(eqm_network_fn))
    eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)
    eqm_optimizer, eqm_opt_state = init_optimiser(eqm_network_lr, eqm_params)

    @jax.jit
    def neural_loss(eqm_params: hk.Params, key: jax.Array):
        key1, key2, key3 = jax.random.split(key, 3)
        eqm_generator = Policy(eqm_network, eqm_params)
        eqm_policy = lambda s: eqm_generator(s, economy)
        excess_demand = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, key1)
        consumer_fov = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, key2)
        avg_bellman = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, num_samples, num_episodes, key3)[0]
        return balance_constant * (excess_demand + consumer_fov) + (1 - balance_constant) * avg_bellman

    @jax.jit
    def update_params(eqm_params, eqm_opt_state, key: jax.Array):
        _, eqm_grad = jax.value_and_grad(neural_loss)(eqm_params, key)
        eqm_updates, eqm_opt_state = eqm_optimizer(eqm_grad, eqm_opt_state, eqm_params)
        eqm_params = optax.apply_updates(eqm_params, eqm_updates)
        return eqm_params, eqm_opt_state

    for epoch in range(num_epochs):
        if epoch % print_iter == 0:
            eqm_generator = Policy(eqm_network, eqm_params)
            eqm_policy = lambda s: eqm_generator(s, economy)
            excess_demand = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, num_samples, num_episodes, next(prng))
            consumer_fov = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, num_samples, num_episodes, next(prng))
            total_fov = excess_demand + consumer_fov
            avg_bellman, max_bellman = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, 100, num_episodes, next(prng))
            total_first_order_violations.append(total_fov)
            avg_excess_demands.append(excess_demand)
            consumer_first_order_violations.append(consumer_fov)
            avg_bellman_errors.append(avg_bellman)
            max_bellman_errors.append(max_bellman)
            print(f'NPM epoch {epoch}: total_fov={total_fov}, bellman={avg_bellman}')
            if compute_exploit:
                exploits, _ = compute_exploitability(economy, eqm_params, exp_lr, num_epochs_exp, num_samples, num_episodes, eqm_network_fn, br_network_fn, print_iter=print_iter)
                exploitabilities.append(exploits[-1])
        eqm_params, eqm_opt_state = update_params(eqm_params, eqm_opt_state, next(prng))

    return (total_first_order_violations, avg_excess_demands, consumer_first_order_violations, avg_bellman_errors, max_bellman_errors, eqm_params), Policy(eqm_network, eqm_params), exploitabilities


def run_method_comparison(economy: MarkovEconomy, *, use_leverage_control: bool, config: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    config = {**DEFAULT_MAIN_CONFIG, **({} if config is None else dict(config))}
    eqm_network_fn, br_network_fn = get_network_family(use_leverage_control)
    start = time.time()
    gap_histories, gap_policy, _, gap_exploitabilities = exploitability_minimization(economy, config['gap_lr'], config['br_lr'], config['exp_lr'], config['num_epochs'], config['num_epochs_exp'], config['num_samples_gap'], config['num_episodes'], eqm_network_fn, br_network_fn, print_iter=config['print_iter'], compute_exploit=True, warmup_lr_multiplier=config['warmup_lr_multiplier'], warmup_epochs=config['warmup_epochs'])
    gap_runtime = time.time() - start
    start = time.time()
    npm_histories, npm_policy, npm_exploitabilities = neural_projection_method(economy, config['npm_lr'], config['exp_lr'], config['balance_constant'], config['num_epochs'], config['num_epochs_exp'], config['num_samples_npm'], config['num_episodes'], eqm_network_fn, br_network_fn, print_iter=config['print_iter'], compute_exploit=True)
    npm_runtime = time.time() - start
    gap_cumul, gap_total, gap_excess, gap_consumer, gap_bellman, gap_max, gap_params_hist = gap_histories
    npm_total, npm_excess, npm_consumer, npm_bellman, npm_max, npm_params = npm_histories
    return {
        'network_mode': 'with_leverage_control' if use_leverage_control else 'without_leverage_control',
        'config': config,
        'comparison': {
            'Total First Order Violation': {'GAP': gap_total, 'NPM': npm_total},
            'Excess Demand Violation': {'GAP': gap_excess, 'NPM': npm_excess},
            'Consumer First-Order Violation': {'GAP': gap_consumer, 'NPM': npm_consumer},
            'Avg Bellman Error': {'GAP': gap_bellman, 'NPM': npm_bellman},
            'Exploitability': {'GAP': gap_exploitabilities, 'NPM': npm_exploitabilities},
            'Max Bellman Error': {'GAP': gap_max, 'NPM': npm_max},
            'Runtime': {'GAP': gap_runtime, 'NPM': npm_runtime},
        },
        'gap': {'final_params': gap_params_hist[-1] if gap_params_hist else gap_policy.params, 'cumulative_regret': gap_cumul, 'runtime_seconds': gap_runtime},
        'npm': {'final_params': npm_params, 'runtime_seconds': npm_runtime},
    }


def run_convergence_benchmark(config: Mapping[str, Any] | None = None, compute_exploit_during_training: bool = True) -> Dict[str, Any]:
    benchmark_config = dict(CONVERGENCE_GAP_CONFIG)
    if config is not None:
        benchmark_config.update(dict(config))
    return run_gap_only_experiment(
        build_convergence_economy(),
        use_leverage_control=True,
        config=benchmark_config,
        compute_exploit_during_training=compute_exploit_during_training,
    )
def sample_random_policy_baseline(economy: MarkovEconomy, *, use_leverage_control: bool, config: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    config = dict(DEFAULT_BASELINE_CONFIG if config is None else config)
    eqm_network_fn, br_network_fn = get_network_family(use_leverage_control)
    prng = hk.PRNGSequence(SEED)
    eqm_network = hk.without_apply_rng(hk.transform(eqm_network_fn))
    metrics = {name: [] for name in ['Total First Order Violation', 'Excess Demand Violation', 'Consumer First-Order Violation', 'Avg Bellman Error', 'Max Bellman Error', 'Exploitability']}
    for sample_idx in range(config['num_random_policies']):
        print(f'Random policy {sample_idx + 1}/{config["num_random_policies"]}')
        eqm_params = eqm_network.init(next(prng), economy.get_initial_state(next(prng)), economy)
        eqm_policy = lambda s, params=eqm_params: Policy(eqm_network, params)(s, economy)
        excess_demand = EconomySimulator.estimate_first_order_seller_violation(economy, eqm_policy, config['num_samples'], config['num_episodes'], next(prng))
        consumer_fov = EconomySimulator.estimate_first_order_consumer_violation(economy, eqm_policy, config['num_samples'], config['num_episodes'], next(prng))
        total_fov = excess_demand + consumer_fov
        avg_bellman, max_bellman = EconomySimulator.estimate_avg_bellman_error(economy, eqm_policy, config['num_samples'], config['num_episodes'], next(prng))
        exploitability_history, _ = compute_exploitability(economy, eqm_params, config['exp_lr'], config['num_epochs_exp'], config['num_samples'], config['num_episodes'], eqm_network_fn, br_network_fn, print_iter=config['print_iter'])
        sample_values = {'Total First Order Violation': total_fov, 'Excess Demand Violation': excess_demand, 'Consumer First-Order Violation': consumer_fov, 'Avg Bellman Error': avg_bellman, 'Max Bellman Error': max_bellman, 'Exploitability': exploitability_history[-1] if exploitability_history else np.nan}
        if any(bool(jnp.isnan(jnp.asarray(value))) for value in sample_values.values()):
            continue
        for metric_name, metric_value in sample_values.items():
            metrics[metric_name].append(metric_value)
    averages = {metric_name: float(np.mean(np.clip(np.asarray(values, dtype=float), a_min=1e-20, a_max=1e6))) for metric_name, values in metrics.items() if len(values) > 0}
    return {'samples': metrics, 'averages': averages, 'num_valid_samples': len(metrics['Exploitability'])}


def normalize_comparison(comparison: Mapping[str, Mapping[str, Any]], averages: Mapping[str, float]) -> Dict[str, Dict[str, np.ndarray]]:
    return {metric_name: {method_name: np.asarray(values, dtype=float) / averages[metric_name] for method_name, values in method_values.items()} for metric_name, method_values in comparison.items() if metric_name != 'Runtime'}


def make_eqm_policy(economy: MarkovEconomy, eqm_params: hk.Params, *, use_leverage_control: bool):
    eqm_network_fn, _ = get_network_family(use_leverage_control)
    eqm_network = hk.without_apply_rng(hk.transform(eqm_network_fn))
    return Policy(eqm_network, eqm_params)


def summarize_policy_behavior(economy: MarkovEconomy, eqm_params: hk.Params, *, use_leverage_control: bool, num_traj_samples: int = 20, num_episodes: int = 30) -> Dict[str, float]:
    policy = make_eqm_policy(economy, eqm_params, use_leverage_control=use_leverage_control)
    rollout = lambda s: policy(s, economy)
    trajectories = [EconomySimulator.sample_trajectory(economy, rollout, num_episodes, key) for key in jax.random.split(jax.random.PRNGKey(SEED), num_traj_samples)]
    commodity_expenses, asset_expenses = [], []
    short_position_rate, mean_portfolio = [], []
    sell_intensity, buy_intensity = [], []
    for traj in trajectories:
        raw_comm_expense = jnp.sum(traj.consumption * traj.commod_price[:, None, :], axis=-1)
        asset_expense = jnp.sum(traj.portfolio * traj.asset_price[:, None, :], axis=-1)
        commodity_expenses.append(jnp.mean(raw_comm_expense))
        asset_expenses.append(jnp.mean(asset_expense))
        short_position_rate.append(jnp.mean((traj.portfolio < 0).astype(jnp.float32)))
        mean_portfolio.append(jnp.mean(traj.portfolio))
        sell_intensity.append(jnp.mean(jnp.clip(-traj.portfolio, a_min=0.0)))
        buy_intensity.append(jnp.mean(jnp.clip(traj.portfolio, a_min=0.0)))
    return {
        'avg_commodity_expense': float(jnp.mean(jnp.asarray(commodity_expenses))),
        'avg_asset_expense': float(jnp.mean(jnp.asarray(asset_expenses))),
        'short_position_rate': float(jnp.mean(jnp.asarray(short_position_rate))),
        'mean_portfolio': float(jnp.mean(jnp.asarray(mean_portfolio))),
        'avg_sell_intensity': float(jnp.mean(jnp.asarray(sell_intensity))),
        'avg_buy_intensity': float(jnp.mean(jnp.asarray(buy_intensity))),
    }


def save_pickle(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        pickle.dump(obj, handle)
    return path


def plot_main_metrics(losses: Mapping[str, Mapping[str, Any]], *, print_iter: int, title: str):
    plot_loss_overlay_dict(dict(losses), print_iter, title)


def evaluate_gap_policy(economy: MarkovEconomy, eqm_params: hk.Params, *, use_leverage_control: bool, exploit_br_lr: float, exploit_epochs: int, num_samples: int, num_episodes: int) -> Dict[str, float]:
    eqm_network_fn, br_network_fn = get_network_family(use_leverage_control)
    eqm_policy = make_eqm_policy(economy, eqm_params, use_leverage_control=use_leverage_control)
    key = jax.random.PRNGKey(SEED)
    seller = float(EconomySimulator.estimate_first_order_seller_violation(economy, lambda s: eqm_policy(s, economy), num_samples, num_episodes, key))
    consumer = float(EconomySimulator.estimate_first_order_consumer_violation(economy, lambda s: eqm_policy(s, economy), num_samples, num_episodes, key))
    avg_bellman = float(EconomySimulator.estimate_avg_bellman_error(economy, lambda s: eqm_policy(s, economy), num_samples, num_episodes, key)[0])
    exploit, _ = compute_exploitability(economy, eqm_params, exploit_br_lr, exploit_epochs, num_samples, num_episodes, eqm_network_fn, br_network_fn, print_iter=max(1, exploit_epochs))
    return {
        'seller_first_order_violation': seller,
        'consumer_first_order_violation': consumer,
        'total_first_order_violation': seller + consumer,
        'avg_bellman_error': avg_bellman,
        'exploitability': float(exploit[-1]),
    }


def run_gap_only_experiment(economy: MarkovEconomy, *, use_leverage_control: bool = True, config: Mapping[str, Any] | None = None, compute_exploit_during_training: bool = False) -> Dict[str, Any]:
    base_config = TUNED_CONTROLLED_GAP_CONFIG if use_leverage_control else DEFAULT_MAIN_CONFIG
    if config is None:
        config = dict(base_config)
    else:
        config = {**base_config, **dict(config)}
    eqm_network_fn, br_network_fn = get_network_family(use_leverage_control)
    start = time.time()
    histories, eqm_policy, _, exploitabilities = exploitability_minimization(
        economy,
        config['gap_lr'],
        config['br_lr'],
        config['exp_lr'],
        config['num_epochs'],
        config['num_epochs_exp'],
        config['num_samples_gap'],
        config['num_episodes'],
        eqm_network_fn,
        br_network_fn,
        print_iter=config['print_iter'],
        compute_exploit=compute_exploit_during_training,
        warmup_lr_multiplier=config['warmup_lr_multiplier'],
        warmup_epochs=config['warmup_epochs'],
    )
    runtime = time.time() - start
    metrics = evaluate_gap_policy(
        economy,
        eqm_policy.params,
        use_leverage_control=use_leverage_control,
        exploit_br_lr=config['exp_lr'],
        exploit_epochs=config['num_epochs_exp'],
        num_samples=config['num_samples_gap'],
        num_episodes=config['num_episodes'],
    )
    return {
        'network_mode': 'with_leverage_control' if use_leverage_control else 'without_leverage_control',
        'config': config,
        'runtime_seconds': runtime,
        'training_history': {
            'cumulative_regret': histories[0],
            'total_first_order_violation': histories[1],
            'excess_demand_violation': histories[2],
            'consumer_first_order_violation': histories[3],
            'avg_bellman_error': histories[4],
            'max_bellman_error': histories[5],
            'exploitability_checkpoints': exploitabilities,
        },
        'final_params': eqm_policy.params,
        'final_metrics': metrics,
    }






