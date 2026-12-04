"""Auditable V2 slotted MEC simulation.

Three serial/parallel branches:
  local task branch: local FIFO, CPU work measured in cycles
  offloaded task branch: transmit FIFO (bytes + coupled cycles) -> edge FIFO
  task completes when BOTH branches complete (for a fractional offload).

An uplink-transmitted chunk enters the edge FIFO at the END of a slot, so
it becomes eligible for edge service in the next slot. This is a discrete
slotted tandem model, not a continuous-time sub-slot scheduler.

All rate values are BYTES/s; input task data values are BYTES; execution times
and delays are SECONDS; energy is JOULES; compute queues are CPU CYCLES.

`average_delay` is the average observed END-TO-END completion time among tasks
finishing in the current slot; the count may be zero. Reward uses a separately
named, clipped queue-aware latency estimate for new tasks, providing dense
learning signals. Distinguishing these two prevents claims that a proxy is an
observed completion latency.
"""
from collections import deque
import numpy as np

from environment.mobility import MobilityModel
from environment.channel import ChannelModel
from environment.task import TaskGenerator


class MECEnvironment:
    def __init__(self, config):
        self.config = config
        self.num_users = int(config.NUM_USERS)
        self.time_slot = float(config.TIME_SLOT)
        self.max_steps = int(config.NUM_STEPS)
        self.base_seed = int(config.RANDOM_SEED)
        self.episode_index = 0
        self.current_step = 0
        self.jobs = {}
        self.local_queue = np.zeros(self.num_users)
        self.transmission_queue_data = np.zeros(self.num_users)
        self.transmission_queue_cycles = np.zeros(self.num_users)
        self.edge_compute_queue = np.zeros(self.num_users)
        self.positions = np.zeros((self.num_users, 2))
        self.channel_gain = np.zeros(self.num_users)
        self.rate = np.zeros(self.num_users)
        self.local_cpu = np.zeros(self.num_users)

    def _initialize_rng(self, seed):
        self.rng = np.random.default_rng(seed)
        self.mobility = MobilityModel(
            self.num_users, self.config.AREA_WIDTH, self.config.AREA_HEIGHT,
            self.config.MIN_SPEED, self.config.MAX_SPEED, seed=seed + 11,
        )
        self.channel = ChannelModel(
            [self.config.MEC_X, self.config.MEC_Y],
            self.config.PATH_LOSS_EXPONENT,
            self.config.REFERENCE_DISTANCE, seed=seed + 17,
        )
        self.task_generator = TaskGenerator(
            self.num_users, self.config.MIN_TASK_DATA, self.config.MAX_TASK_DATA,
            self.config.MIN_TASK_CYCLES, self.config.MAX_TASK_CYCLES, seed=seed + 23,
        )

    def reset(self, seed=None):
        if seed is None:
            chosen_seed = self.base_seed + self.episode_index
            self.episode_index += 1
        else:
            chosen_seed = int(seed)
        self._initialize_rng(chosen_seed)
        self.current_step = 0
        self.next_job_id = 0
        self.jobs = {}
        self.local_fifo = [deque() for _ in range(self.num_users)]
        self.tx_fifo = [deque() for _ in range(self.num_users)]
        self.edge_fifo = [deque() for _ in range(self.num_users)]
        self.local_queue = np.zeros(self.num_users)
        self.transmission_queue_data = np.zeros(self.num_users)
        self.transmission_queue_cycles = np.zeros(self.num_users)
        self.edge_compute_queue = np.zeros(self.num_users)
        self.cumulative_local_arrived_cycles = np.zeros(self.num_users)
        self.cumulative_edge_arrived_cycles = np.zeros(self.num_users)
        self.cumulative_transmit_arrived_bytes = np.zeros(self.num_users)
        self.cumulative_local_processed_cycles = np.zeros(self.num_users)
        self.cumulative_edge_processed_cycles = np.zeros(self.num_users)
        self.cumulative_transmitted_bytes = np.zeros(self.num_users)
        self.positions = np.asarray(self.mobility.reset(), float)
        self.local_cpu = self.rng.uniform(
            self.config.LOCAL_CPU_MIN, self.config.LOCAL_CPU_MAX, self.num_users,
        )
        self.channel_gain = self.channel.calculate_channel_gain(self.positions)
        default_bw = np.full(self.num_users, self.config.TOTAL_BANDWIDTH / self.num_users)
        default_power = np.full(self.num_users, self.config.DEFAULT_POWER)
        self.rate = self.channel.rate_from_gain(
            self.channel_gain, default_bw, default_power, self.config.NOISE_DENSITY,
        )
        return self._get_state(arrival_rate=0.0)

    def get_arrival_rate(self):
        step = self.current_step
        cfg = self.config
        if step < cfg.LOAD_STAGE_1:
            return float(cfg.ARRIVAL_LOW)
        if step < cfg.LOAD_STAGE_2:
            return float(cfg.ARRIVAL_NORMAL)
        if step < cfg.LOAD_STAGE_3:
            return float(cfg.ARRIVAL_HIGH)
        if step < cfg.LOAD_STAGE_4:
            return float(cfg.ARRIVAL_LOW)
        return float(cfg.ARRIVAL_NORMAL)

    def _get_state(self, arrival_rate):
        # Preserve the original observation schema (72 dims for ten users).
        return {
            'positions': self.positions.copy(),
            'channel_gain': self.channel_gain.copy(),
            'rate': self.rate.copy(),  # bytes / second; previous allocation observed
            'local_queue': self.local_queue.copy(),
            'transmission_queue': self.transmission_queue_data.copy(),
            'transmission_queue_cycles': self.transmission_queue_cycles.copy(),
            'edge_compute_queue': self.edge_compute_queue.copy(),
            'total_queue': (
                self.local_queue + self.transmission_queue_cycles + self.edge_compute_queue
            ).copy(),
            'arrival_rate': float(arrival_rate),
            'time': int(self.current_step),
        }

    def _parse_action(self, action):
        n = self.num_users
        if action is None:
            return (np.full(n, self.config.DEFAULT_OFFLOAD_RATIO), 1.0, 1.0)
        if isinstance(action, dict):
            offload = np.asarray(action.get(
                'offload_ratio', np.full(n, self.config.DEFAULT_OFFLOAD_RATIO)), float,
            ).reshape(-1)
            b = float(action.get('bandwidth_scale', 1.0))
            c = float(action.get('edge_cpu_scale', 1.0))
        else:
            x = np.asarray(action, float).reshape(-1)
            if x.size not in (n, n + 2):
                raise ValueError(f'action must have {n} or {n+2} elements; got {x.size}')
            offload = x[:n]
            b, c = (float(x[n]), float(x[n+1])) if x.size == n + 2 else (1.0, 1.0)
        if offload.size != n or not np.all(np.isfinite(offload)) or not np.isfinite([b, c]).all():
            raise ValueError('action shape and values must be finite')
        return np.clip(offload, 0., 1.), float(np.clip(b, 0., 1.)), float(np.clip(c, 0., 1.))

    @staticmethod
    def _allocate(total, scale, weights):
        # Match legacy actuation limits: reserve 20%..100% of total capacity.
        effective_total = float(total) * (0.2 + 0.8 * float(scale))
        weights = np.maximum(np.asarray(weights, float), 0.) + 0.05
        return effective_total * weights / np.sum(weights)

    def _allocate_bandwidth(self, offload_ratio, bandwidth_scale, channel_gain):
        tx_pressure = self.transmission_queue_data / max(
            float(self.config.MAX_TASK_DATA), 1.,
        )
        mean_gain = max(float(np.mean(channel_gain)), 1e-24)
        scores = (0.5 * offload_ratio + 0.3 * tx_pressure +
                  0.2 * np.clip(channel_gain / mean_gain, 0., 10.))
        return self._allocate(self.config.TOTAL_BANDWIDTH, bandwidth_scale, scores)

    def _allocate_edge_cpu(self, offload_ratio, edge_cpu_scale):
        backlog = (self.edge_compute_queue + self.transmission_queue_cycles) / 1e9
        scores = 0.6 * backlog + 0.4 * offload_ratio
        return self._allocate(self.config.EDGE_CPU_CAPACITY, edge_cpu_scale, scores)

    @staticmethod
    def _serve_fifo(queue, budget, key, on_served):
        """Drain a FIFO with a bounded service budget and a consumption callback."""
        total = 0.0
        while budget > 1e-10 and queue:
            entry = queue[0]
            available = entry[key]
            consumed = min(available, budget)
            entry[key] -= consumed
            total += consumed
            budget -= consumed
            on_served(entry, consumed, available)
            if entry[key] < 1e-9:
                queue.popleft()
        return total

    def _create_jobs(self, task_data, task_cycles, offload_ratio):
        local_arrived = np.zeros(self.num_users)
        edge_arrived = np.zeros(self.num_users)
        tx_arrived = np.zeros(self.num_users)
        for i in range(self.num_users):
            if task_cycles[i] <= 0:
                continue
            x = float(offload_ratio[i])
            local_c = task_cycles[i] * (1.0 - x)
            edge_c = task_cycles[i] * x
            edge_bytes = task_data[i] * x
            job_id = self.next_job_id
            self.next_job_id += 1
            self.jobs[job_id] = {
                'user': i, 'arrival_slot': self.current_step,
                'local_remaining': local_c, 'edge_remaining': edge_c,
                'local_done': local_c <= 1e-8,
                'edge_done': edge_c <= 1e-8,
            }
            if local_c > 1e-8:
                self.local_fifo[i].append({'job_id': job_id, 'cycles': local_c})
            if edge_c > 1e-8:
                self.tx_fifo[i].append({
                    'job_id': job_id, 'bytes': edge_bytes, 'cycles': edge_c,
                })
            local_arrived[i] = local_c
            edge_arrived[i] = edge_c
            tx_arrived[i] = edge_bytes
        self.local_queue += local_arrived
        self.transmission_queue_cycles += edge_arrived
        self.transmission_queue_data += tx_arrived
        self.cumulative_local_arrived_cycles += local_arrived
        self.cumulative_edge_arrived_cycles += edge_arrived
        self.cumulative_transmit_arrived_bytes += tx_arrived
        return local_arrived, edge_arrived, tx_arrived

    def _serve_local(self):
        served = np.zeros(self.num_users)
        for i in range(self.num_users):
            def on_served(chunk, taken, before):
                job = self.jobs[chunk['job_id']]
                job['local_remaining'] = max(0., job['local_remaining'] - taken)
                if job['local_remaining'] <= 1e-7:
                    job['local_done'] = True
            served[i] = self._serve_fifo(
                self.local_fifo[i], self.local_cpu[i]*self.time_slot,
                'cycles', on_served,
            )
        self.local_queue = np.maximum(0., self.local_queue - served)
        self.cumulative_local_processed_cycles += served
        return served

    def _serve_edge(self, edge_cpu):
        served = np.zeros(self.num_users)
        for i in range(self.num_users):
            def on_served(chunk, taken, before):
                job = self.jobs[chunk['job_id']]
                job['edge_remaining'] = max(0., job['edge_remaining'] - taken)
                if job['edge_remaining'] <= 1e-7:
                    job['edge_done'] = True
            served[i] = self._serve_fifo(
                self.edge_fifo[i], edge_cpu[i]*self.time_slot,
                'cycles', on_served,
            )
        self.edge_compute_queue = np.maximum(0., self.edge_compute_queue - served)
        self.cumulative_edge_processed_cycles += served
        return served

    def _serve_uplink(self, rate):
        data_served = np.zeros(self.num_users)
        cycles_transferred = np.zeros(self.num_users)
        for i in range(self.num_users):
            budget = max(0., rate[i]*self.time_slot)
            while budget > 1e-10 and self.tx_fifo[i]:
                chunk = self.tx_fifo[i][0]
                available_bytes = chunk['bytes']
                sent = min(available_bytes, budget)
                # Use THIS job's compute density, including historical backlog.
                moved_cycles = chunk['cycles'] * sent / available_bytes
                chunk['bytes'] = max(0., available_bytes - sent)
                chunk['cycles'] = max(0., chunk['cycles'] - moved_cycles)
                data_served[i] += sent
                cycles_transferred[i] += moved_cycles
                budget -= sent
                self.edge_fifo[i].append({
                    'job_id': chunk['job_id'], 'cycles': moved_cycles,
                })
                if chunk['bytes'] <= 1e-8:
                    self.tx_fifo[i].popleft()
        self.transmission_queue_data = np.maximum(0., self.transmission_queue_data - data_served)
        self.transmission_queue_cycles = np.maximum(
            0., self.transmission_queue_cycles - cycles_transferred,
        )
        self.edge_compute_queue += cycles_transferred
        self.cumulative_transmitted_bytes += data_served
        return data_served, cycles_transferred

    def _completed(self):
        delays = []
        for jid, job in list(self.jobs.items()):
            if job['local_done'] and job['edge_done']:
                # Slot-end completion. End-to-end delay includes queue residence.
                delays.append((self.current_step + 1 - job['arrival_slot']) * self.time_slot)
                del self.jobs[jid]
        return np.asarray(delays, dtype=float)

    def _conservation(self):
        return {
            'local_workload_residual_cycles': (
                self.cumulative_local_arrived_cycles -
                self.cumulative_local_processed_cycles - self.local_queue
            ).copy(),
            'offloaded_workload_residual_cycles': (
                self.cumulative_edge_arrived_cycles -
                self.cumulative_edge_processed_cycles -
                self.edge_compute_queue - self.transmission_queue_cycles
            ).copy(),
            'transmission_data_residual_bytes': (
                self.cumulative_transmit_arrived_bytes -
                self.cumulative_transmitted_bytes - self.transmission_queue_data
            ).copy(),
        }

    def step(self, action=None):
        if not hasattr(self, 'local_fifo'):
            raise RuntimeError('call reset() before step()')
        if self.current_step >= self.max_steps:
            raise RuntimeError('episode ended; call reset()')
        cfg, n, dt = self.config, self.num_users, self.time_slot
        arrival_rate = self.get_arrival_rate()
        offload, bw_scale, cpu_scale = self._parse_action(action)
        self.positions = np.asarray(self.mobility.step(dt), float)
        self.channel_gain = self.channel.calculate_channel_gain(self.positions)
        power = np.full(n, cfg.DEFAULT_POWER)
        tasks = self.task_generator.generate(arrival_rate)
        task_data = np.asarray(tasks['data_size'], float)
        task_cycles = np.asarray(tasks['cpu_cycles'], float)
        task_arrival = np.asarray(tasks['arrival'], int)

        edge_queue_before = self.edge_compute_queue.copy()
        prior_local = self.local_queue.copy()
        prior_tx = self.transmission_queue_data.copy()
        prior_tx_cycles = self.transmission_queue_cycles.copy()
        prior_edge = self.edge_compute_queue.copy()
        # Resource allocation and rates are ACTION-DEPENDENT in the same slot.
        bandwidth = self._allocate_bandwidth(offload, bw_scale, self.channel_gain)
        edge_cpu = self._allocate_edge_cpu(offload, cpu_scale)
        rate = self.channel.rate_from_gain(
            self.channel_gain, bandwidth, power, cfg.NOISE_DENSITY,
        )
        self.rate = rate.copy()
        local_arrived, edge_arrived, tx_arrived = self._create_jobs(
            task_data, task_cycles, offload,
        )
        # Queue-aware predicted response time of newly arrived tasks, in s.
        # This is an ESTIMATE (for reward), not measured job completion delay.
        local_branch = (prior_local + local_arrived) / np.maximum(self.local_cpu, 1.)
        tx_branch = (prior_tx + tx_arrived) / np.maximum(rate, 1.)
        edge_branch = (
            prior_edge + prior_tx_cycles + edge_arrived
        ) / np.maximum(edge_cpu, 1.)
        offload_branch = tx_branch + edge_branch + dt  # one-slot tandem delay
        has_local = local_arrived > 1e-8
        has_edge = edge_arrived > 1e-8
        estimated_delay = np.maximum(
            np.where(has_local, local_branch, 0.),
            np.where(has_edge, offload_branch, 0.),
        )
        delay_for_reward = np.minimum(estimated_delay, cfg.MAX_DELAY_PROXY_S)
        new_job_delay_mean = float(np.sum(delay_for_reward) / max(1, int(np.sum(task_arrival))))
        # The edge first processes OLD inbound work; new uplink chunks become
        # eligible at the START OF THE NEXT SLOT, ensuring a slotted pipeline.
        local_processed = self._serve_local()
        edge_processed = self._serve_edge(edge_cpu)
        transmitted_data, edge_cycles_transferred = self._serve_uplink(rate)
        completed_delays_s = self._completed()
        growth = self.edge_compute_queue - edge_queue_before
        positive_growth = np.maximum(growth, 0.)
        total_compute_queue = self.local_queue + self.edge_compute_queue
        pending_compute_queue = total_compute_queue + self.transmission_queue_cycles
        # Consumption refers to work actually serviced, not tasks newly offered.
        local_energy = cfg.CPU_KAPPA * (self.local_cpu**2) * local_processed
        transmission_energy = power * np.divide(
            transmitted_data, rate, out=np.zeros(n), where=rate>0,
        )
        edge_energy = cfg.EDGE_CPU_KAPPA * (edge_cpu**2) * edge_processed
        total_energy = local_energy + transmission_energy + edge_energy
        # ACTUAL work performed / maximum physical capacity, not provisioning.
        edge_busy_fraction = float(np.sum(edge_processed) / (cfg.EDGE_CPU_CAPACITY * dt))
        edge_reserved_fraction = float(np.sum(edge_cpu) / cfg.EDGE_CPU_CAPACITY)
        bw_reserved_fraction = float(np.sum(bandwidth) / cfg.TOTAL_BANDWIDTH)
        bw_busy_fraction = float(np.sum(
            np.divide(transmitted_data, np.maximum(rate, 1e-12) * dt,
                      out=np.zeros(n), where=rate>0) * bandwidth,
        ) / cfg.TOTAL_BANDWIDTH)
        avg_energy = float(np.mean(total_energy))
        avg_queue = float(np.mean(pending_compute_queue))
        avg_edge_growth = float(np.mean(positive_growth))
        # Four physical objectives plus two explicit reservation-cost terms.
        reward_terms = {
            'estimated_delay': float(cfg.ALPHA_DELAY * new_job_delay_mean),
            'energy': float(cfg.BETA_ENERGY * avg_energy),
            'backlog': float(cfg.GAMMA_QUEUE * avg_queue / 1e9),
            'positive_edge_growth': float(cfg.DELTA_QUEUE_GROWTH * avg_edge_growth / 1e9),
            'bandwidth_reservation': float(cfg.ETA_BANDWIDTH_RESERVATION * bw_reserved_fraction),
            'cpu_reservation': float(cfg.ETA_EDGE_CPU_RESERVATION * edge_reserved_fraction),
        }
        reward = -float(sum(reward_terms.values()))
        self.current_step += 1
        measured_mean_delay = (
            float(np.mean(completed_delays_s)) if len(completed_delays_s) else 0.
        )
        state = self._get_state(arrival_rate)
        info = {
            'time': self.current_step, 'arrival_rate': arrival_rate,
            'positions': self.positions.copy(), 'channel_gain': self.channel_gain.copy(),
            'rate': rate.copy(), 'rate_unit': 'bytes/s',
            'task_arrival': task_arrival.copy(), 'task_data': task_data.copy(),
            'task_cycles': task_cycles.copy(), 'offload_ratio': offload.copy(),
            'bandwidth_scale': bw_scale, 'edge_cpu_scale': cpu_scale,
            'bandwidth': bandwidth.copy(), 'power': power.copy(),
            'edge_cpu': edge_cpu.copy(),
            'local_processed': local_processed.copy(), 'transmitted_data': transmitted_data.copy(),
            'edge_cycles_transferred': edge_cycles_transferred.copy(),
            'edge_processed': edge_processed.copy(),
            'local_queue': self.local_queue.copy(),
            'transmission_queue_data': self.transmission_queue_data.copy(),
            'transmission_queue_cycles': self.transmission_queue_cycles.copy(),
            'edge_compute_queue': self.edge_compute_queue.copy(),
            'total_compute_queue': total_compute_queue.copy(),
            'pending_compute_queue': pending_compute_queue.copy(),
            'transmission_queue': float(np.mean(self.transmission_queue_data)),
            'queue_length': avg_queue, 'average_queue': avg_queue,
            'average_edge_queue': float(np.mean(self.edge_compute_queue)),
            'edge_queue_before': edge_queue_before, 'edge_queue_after': self.edge_compute_queue.copy(),
            'edge_queue_growth': growth.copy(),
            'positive_edge_queue_growth': positive_growth.copy(),
            'average_edge_queue_growth': avg_edge_growth,
            'estimated_task_delay_s': estimated_delay.copy(),
            'task_delay': estimated_delay.copy(), # legacy alias; proxy, NOT observed
            'estimated_delay_for_reward_s': new_job_delay_mean,
            'completed_task_delays_s': completed_delays_s.copy(),
            'completed_task_count': int(len(completed_delays_s)),
            'unfinished_task_count': int(len(self.jobs)),
            'average_delay': measured_mean_delay,
            'average_delay_s': measured_mean_delay,
            'average_delay_ms': measured_mean_delay*1000.,
            'average_energy': avg_energy,
            'local_energy': local_energy.copy(), 'transmission_energy': transmission_energy.copy(),
            'edge_energy': edge_energy.copy(), 'total_energy': total_energy.copy(),
            'resource_utilization': edge_busy_fraction,
            'edge_cpu_busy_fraction': edge_busy_fraction,
            'edge_cpu_reserved_fraction': edge_reserved_fraction,
            'bandwidth_reserved_fraction': bw_reserved_fraction,
            'bandwidth_busy_fraction': bw_busy_fraction,
            'reward_terms': reward_terms.copy(), 'reward': reward,
            'queue_unit': 'cycles', 'delay_unit': 'seconds', 'energy_unit': 'joules',
            'conservation': self._conservation(),
        }
        return state, reward, info
