# environment/task.py

import numpy as np


class TaskGenerator:

    def __init__(
        self,
        num_users,
        min_data,
        max_data,
        min_cycles,
        max_cycles,
        seed=42
    ):

        self.num_users = num_users

        self.min_data = min_data
        self.max_data = max_data

        self.min_cycles = min_cycles
        self.max_cycles = max_cycles

        self.rng = np.random.default_rng(seed)

    def generate(self, arrival_rate):

        # =====================================
        # 1. 任务到达
        # =====================================

        arrivals = (
            self.rng.random(self.num_users)
            < arrival_rate
        )

        # =====================================
        # 2. 生成任务数据量
        # =====================================

        data_size = self.rng.uniform(
            self.min_data,
            self.max_data,
            self.num_users
        )

        # =====================================
        # 3. 生成任务计算量
        # =====================================

        cpu_cycles = self.rng.uniform(
            self.min_cycles,
            self.max_cycles,
            self.num_users
        )

        # =====================================
        # 4. 没有任务到达的用户置零
        # =====================================

        data_size *= arrivals

        cpu_cycles *= arrivals

        return {
            "arrival": arrivals.astype(int),

            "data_size": data_size,

            "cpu_cycles": cpu_cycles
        }