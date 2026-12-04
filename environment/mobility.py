# environment/mobility.py

import numpy as np


class MobilityModel:
    """
    用户移动模型
    """

    def __init__(
        self,
        num_users,
        area_width,
        area_height,
        min_speed=1.0,
        max_speed=5.0,
        seed=42
    ):

        self.num_users = num_users
        self.area_width = area_width
        self.area_height = area_height

        self.min_speed = min_speed
        self.max_speed = max_speed

        self.rng = np.random.default_rng(seed)

        # 初始化用户位置
        self.positions = self.rng.uniform(
            low=[0, 0],
            high=[area_width, area_height],
            size=(num_users, 2)
        )

        # 初始化用户速度
        self.speeds = self.rng.uniform(
            min_speed,
            max_speed,
            num_users
        )

        # 初始化移动方向
        self.angles = self.rng.uniform(
            0,
            2 * np.pi,
            num_users
        )

    def reset(self):

        self.positions = self.rng.uniform(
            low=[0, 0],
            high=[self.area_width, self.area_height],
            size=(self.num_users, 2)
        )

        self.speeds = self.rng.uniform(
            self.min_speed,
            self.max_speed,
            self.num_users
        )

        self.angles = self.rng.uniform(
            0,
            2 * np.pi,
            self.num_users
        )

        return self.positions.copy()

    def step(self, time_slot):

        # 根据当前速度和方向计算位移
        dx = (
            self.speeds
            * np.cos(self.angles)
            * time_slot
        )

        dy = (
            self.speeds
            * np.sin(self.angles)
            * time_slot
        )

        self.positions[:, 0] += dx
        self.positions[:, 1] += dy

        # 边界反弹
        for i in range(self.num_users):

            if self.positions[i, 0] < 0:
                self.positions[i, 0] = 0
                self.angles[i] = np.pi - self.angles[i]

            elif self.positions[i, 0] > self.area_width:
                self.positions[i, 0] = self.area_width
                self.angles[i] = np.pi - self.angles[i]

            if self.positions[i, 1] < 0:
                self.positions[i, 1] = 0
                self.angles[i] = -self.angles[i]

            elif self.positions[i, 1] > self.area_height:
                self.positions[i, 1] = self.area_height
                self.angles[i] = -self.angles[i]

        # 加入轻微方向变化
        angle_noise = self.rng.normal(
            0,
            0.05,
            self.num_users
        )

        self.angles += angle_noise

        return self.positions.copy()

    def get_positions(self):

        return self.positions.copy()