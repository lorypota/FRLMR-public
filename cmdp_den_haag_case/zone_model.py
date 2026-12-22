from __future__ import annotations

import random

import numpy as np

OCCUPANCY_BIN_SIZE = 0.01
ZONE_ACTIONS = (
    -0.30,
    -0.25,
    -0.20,
    -0.15,
    -0.10,
    -0.05,
    0.0,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
)


def generate_separate_event_demand(node_list, num_days, zone_demand_params, time_slots):
    num_zones = int(np.sum(node_list))
    if len(zone_demand_params) != num_zones:
        raise ValueError(
            f"Expected {num_zones} zone demand parameter rows, "
            f"got {len(zone_demand_params)}"
        )

    all_days_demand_vectors = []
    transformed_demand_vectors = []

    for _day in range(num_days):
        daily_arrivals = np.zeros((num_zones, 24), dtype=np.int64)
        daily_departures = np.zeros((num_zones, 24), dtype=np.int64)
        for zone, zone_params in enumerate(zone_demand_params):
            for params, (start, end) in zip(zone_params, time_slots, strict=True):
                lambda_arrivals, lambda_departures = params
                daily_arrivals[zone, start:end] = np.random.poisson(
                    lambda_arrivals, size=end - start
                )
                daily_departures[zone, start:end] = np.random.poisson(
                    lambda_departures, size=end - start
                )
        all_days_demand_vectors.append(
            {
                "arrivals": daily_arrivals,
                "departures": daily_departures,
            }
        )

        transformed_day = []
        for zone in range(daily_arrivals.shape[0]):
            transformed_zone = []
            for hour in range(24):
                events = [1] * int(daily_arrivals[zone, hour])
                events.extend([-1] * int(daily_departures[zone, hour]))
                if events:
                    np.random.shuffle(events)
                else:
                    events = [0]
                transformed_zone.append(events)
            transformed_day.append(transformed_zone)
        transformed_demand_vectors.append(transformed_day)

    return all_days_demand_vectors, transformed_demand_vectors


def generate_od_event_demand(
    num_days,
    od_rates,
    outside_arrival_rates,
    outside_departure_rates,
    time_slots,
):
    """Flow-consistent demand: every trip has an origin and a destination.

    Args:
        od_rates: Trips per hour as an array [period, origin, destination].
        outside_arrival_rates: Arrivals per hour from outside, [period, zone].
        outside_departure_rates: Departures per hour to outside, [period, zone].

    Returns the same per-day arrival and departure counts as
    generate_separate_event_demand, and for each day and hour a shuffled
    array of (origin, destination) trips, with -1 standing for outside.
    """
    num_zones = od_rates.shape[1]
    all_days_demand_vectors = []
    all_days_trips = []

    for _day in range(num_days):
        daily_arrivals = np.zeros((num_zones, 24), dtype=np.int64)
        daily_departures = np.zeros((num_zones, 24), dtype=np.int64)
        daily_trips = []
        for period, (start, end) in enumerate(time_slots):
            for hour in range(start, end):
                counts = np.random.poisson(od_rates[period])
                origins, destinations = np.nonzero(counts)
                trips = np.repeat(
                    np.column_stack([origins, destinations]),
                    counts[origins, destinations],
                    axis=0,
                )
                from_outside = np.random.poisson(outside_arrival_rates[period])
                to_outside = np.random.poisson(outside_departure_rates[period])
                zones = np.arange(num_zones)
                trips = np.vstack(
                    [
                        trips,
                        np.column_stack(
                            [
                                np.full(from_outside.sum(), -1),
                                np.repeat(zones, from_outside),
                            ]
                        ),
                        np.column_stack(
                            [
                                np.repeat(zones, to_outside),
                                np.full(to_outside.sum(), -1),
                            ]
                        ),
                    ]
                )
                np.random.shuffle(trips)
                daily_trips.append(trips)
                daily_departures[:, hour] = counts.sum(axis=1) + to_outside
                daily_arrivals[:, hour] = counts.sum(axis=0) + from_outside
        all_days_demand_vectors.append(
            {"arrivals": daily_arrivals, "departures": daily_departures}
        )
        all_days_trips.append(daily_trips)

    return all_days_demand_vectors, all_days_trips


def available_zone_actions(state) -> tuple[float, ...]:
    occupancy = round(float(state[0]), 2)
    return tuple(
        action for action in ZONE_ACTIONS if 0.0 <= round(occupancy + action, 2) <= 1.0
    )


def occupancy_bin(bikes: int, capacity: int) -> float:
    if capacity <= 0:
        return 0.0
    occupancy = min(1.0, max(0.0, bikes / capacity))
    return round(round(occupancy / OCCUPANCY_BIN_SIZE) * OCCUPANCY_BIN_SIZE, 2)


def limit_zone_additions(actions, graph, fleet_size) -> None:
    """Set to zero the additions that do not fit under the fleet cap.

    Removals are applied first. Additions are then granted in random order
    while the vehicles on the street stay within fleet_size; the rest are
    rejected whole.
    """
    nodes = [graph.nodes[zone] for zone in range(len(actions))]
    # Vehicle changes exactly as ZoneCMDPEnv.step applies them
    deltas = [
        min(
            node["capacity"],
            max(0, node["bikes"] + int(round(float(action) * node["capacity"]))),
        )
        - node["bikes"]
        for action, node in zip(actions, nodes, strict=True)
    ]
    total_bikes = sum(node["bikes"] for node in nodes)
    budget = fleet_size - total_bikes - sum(d for d in deltas if d < 0)
    additions = [zone for zone, delta in enumerate(deltas) if delta > 0]
    random.shuffle(additions)
    for zone in additions:
        if deltas[zone] <= budget:
            budget -= deltas[zone]
        else:
            actions[zone] = 0.0


class ZoneRebalancingAgent:
    def __init__(self, category, epsilon=1, epsilon_decay=8.25e-7, min_epsilon=0.01):
        self.learning_rate = 0.01
        self.discount_factor = 0.9
        self.q_table = {}
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.category = category

    def set_epsilon(self, value):
        self.epsilon = value

    def get_q_value(self, state, action):
        key = ((round(float(state[0]), 2), int(state[1])), float(action))
        return self.q_table.get(key, 0)

    def update_q_table(self, state, action, reward, next_state):
        actions = available_zone_actions(next_state)
        max_q_next = max(self.get_q_value(next_state, a) for a in actions)
        q_current = self.get_q_value(state, action)
        q_new = q_current + self.learning_rate * (
            reward + self.discount_factor * max_q_next - q_current
        )
        self.q_table[((round(float(state[0]), 2), int(state[1])), float(action))] = (
            q_new
        )

    def decide_action(self, state):
        actions = available_zone_actions(state)
        if random.random() < self.epsilon:
            return random.choice(actions)
        q_values = [self.get_q_value(state, action) for action in actions]
        return actions[int(np.argmax(q_values))]

    def update_epsilon(self):
        if self.epsilon > self.min_epsilon:
            self.epsilon = max(self.min_epsilon, self.epsilon - self.epsilon_decay)


class ZoneCMDPEnv:
    def __init__(
        self,
        graph,
        demand_vectors,
        lambdas,
        gamma,
        station_params,
        failure_cost_coef=0.0,
    ):
        self.G = graph
        self.demand_vectors = demand_vectors
        self.num_days = len(demand_vectors)
        self.num_zones = len(list(self.G.nodes))
        self.hour = 0
        self.day = 0
        self.next_rebalancing_hour = 11
        self.lambdas = lambdas
        self.gamma = gamma
        self.csi = 0.3
        self.station_params = station_params
        self.failure_cost_coef = failure_cost_coef

    @property
    def current_period(self):
        return 0 if self.next_rebalancing_hour == 23 else 1

    def _state_for_zone(self, zone, time):
        node = self.G.nodes[zone]
        return [occupancy_bin(node["bikes"], node["capacity"]), time]

    def _simulate_hour(self, failures):
        for zone in range(self.num_zones):
            node = self.G.nodes[zone]
            n_bikes = node["bikes"]
            capacity = node["capacity"]

            demand_list = self.demand_vectors[self.day][zone][self.hour]
            for demand_change in demand_list:
                n_bikes += demand_change
                if n_bikes < 0:
                    n_bikes = 0
                    failures[zone] += 1
                elif n_bikes > capacity:
                    n_bikes = capacity

            node["bikes"] = n_bikes

    def get_state(self):
        failures = [0] * self.num_zones

        time = 0 if self.next_rebalancing_hour == 11 else 1
        while self.hour <= self.next_rebalancing_hour:
            self._simulate_hour(failures)
            self.hour += 1

        state = np.zeros((self.num_zones, 2), dtype=float)
        for zone in range(self.num_zones):
            state[zone] = self._state_for_zone(zone, time)

        self.next_rebalancing_hour = 23 if self.hour == 12 else 11
        if self.next_rebalancing_hour == 11:
            self.day += 1
            self.hour = 0
            if self.day == self.num_days:
                self.day = 0

        return state, failures

    def compute_reward(self, failures, post_action_occupancy, bike_deltas):
        base_rewards = np.zeros(self.num_zones)
        reb_costs = np.zeros(self.num_zones)
        current_period = self.current_period

        for zone in range(self.num_zones):
            cat = self.G.nodes[zone]["station"]
            p = self.station_params[cat]

            rebalancing_penalty = 1 if bike_deltas[zone] != 0 else 0
            reb_cost = self.gamma * p["phi"] * rebalancing_penalty

            base_rewards[zone] -= self.failure_cost_coef * failures[zone]
            base_rewards[zone] -= reb_cost
            reb_costs[zone] = reb_cost

            if self.next_rebalancing_hour == 23:
                target = p["evening_target"] / 100
                threshold = p["evening_threshold"] / 100
            else:
                target = p["morning_target"] / 100
                threshold = p["morning_threshold"] / 100

            deviation = abs(post_action_occupancy[zone] - target)
            if deviation > threshold:
                base_rewards[zone] -= self.csi * (deviation - threshold) * 100

        rewards = base_rewards.copy()
        for zone in range(self.num_zones):
            cat = self.G.nodes[zone]["station"]
            if cat in self.lambdas:
                rewards[zone] -= self.lambdas[cat][current_period] * failures[zone]

        return rewards, base_rewards, reb_costs

    def reset(self):
        self.hour = 0
        self.day = 0
        self.next_rebalancing_hour = 11

        state = np.zeros((self.num_zones, 2), dtype=float)
        for zone in range(self.num_zones):
            state[zone] = self._state_for_zone(zone, 0)
        return state

    def step(self, actions):
        post_action_occupancy = np.zeros(self.num_zones, dtype=float)
        bike_deltas = np.zeros(self.num_zones, dtype=np.int64)

        for zone in range(self.num_zones):
            node = self.G.nodes[zone]
            capacity = node["capacity"]
            before = node["bikes"]
            delta = int(round(float(actions[zone]) * capacity))
            after = min(capacity, max(0, before + delta))
            node["bikes"] = after
            bike_deltas[zone] = after - before
            post_action_occupancy[zone] = after / capacity if capacity > 0 else 0.0

        state, failures = self.get_state()
        reward, base_reward, reb_costs = self.compute_reward(
            failures, post_action_occupancy, bike_deltas
        )

        return state, reward, base_reward, failures, reb_costs


class ODZoneCMDPEnv(ZoneCMDPEnv):
    """Zones coupled by trips: a failed departure produces no arrival.

    demand_vectors holds, for each day and hour, an array of
    (origin, destination) trips from generate_od_event_demand.
    """

    def _simulate_hour(self, failures):
        # Plain lists keep this loop fast; the result is written back below
        zones = range(self.num_zones)
        bikes = [self.G.nodes[zone]["bikes"] for zone in zones]
        capacity = [self.G.nodes[zone]["capacity"] for zone in zones]
        for origin, destination in self.demand_vectors[self.day][self.hour].tolist():
            if origin >= 0:
                if bikes[origin] == 0:
                    failures[origin] += 1
                    continue
                bikes[origin] -= 1
            if destination >= 0 and bikes[destination] < capacity[destination]:
                bikes[destination] += 1
        for zone in zones:
            self.G.nodes[zone]["bikes"] = bikes[zone]
