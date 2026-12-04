"""Rayleigh-fading Shannon uplink model, with consistent byte/s units.

At most one independent fading realization is sampled per slot. Bandwidth
allocation changes data rate using the SAME channel gains, rather than
redrawing fading after a control action.
"""
import numpy as np


class ChannelModel:
    def __init__(self, mec_position, path_loss_exponent=3.5,
                 reference_distance=1.0, seed=42):
        self.mec_position = np.asarray(mec_position, dtype=float)
        self.path_loss_exponent = float(path_loss_exponent)
        self.reference_distance = float(reference_distance)
        self.rng = np.random.default_rng(seed)

    def calculate_channel_gain(self, positions):
        positions = np.asarray(positions, dtype=float)
        distance = np.maximum(
            np.linalg.norm(positions - self.mec_position, axis=1),
            self.reference_distance,
        )
        path_loss = (self.reference_distance / distance) ** self.path_loss_exponent
        # Unit-mean Rayleigh power fading (exponential with mean 1).
        return path_loss * self.rng.exponential(scale=1.0, size=len(distance))

    @staticmethod
    def rate_from_gain(channel_gain, bandwidth, power, noise_density):
        """Return per-user uplink data rates in BYTES/s (Shannon is bits/s)."""
        gain, bw, power = np.broadcast_arrays(
            np.asarray(channel_gain, float), np.asarray(bandwidth, float),
            np.asarray(power, float),
        )
        if noise_density <= 0:
            raise ValueError('noise_density must be positive')
        if np.any(bw < 0) or np.any(power < 0) or np.any(gain < 0):
            raise ValueError('gain, bandwidth and power must be nonnegative')
        bits_per_second = np.zeros(gain.shape, dtype=float)
        active = bw > 0
        snr = np.zeros_like(gain)
        snr[active] = power[active] * gain[active] / (noise_density * bw[active])
        bits_per_second[active] = bw[active] * np.log2(1.0 + snr[active])
        return bits_per_second / 8.0

    def calculate_rate(self, positions, bandwidth, power, noise_density):
        gain = self.calculate_channel_gain(positions)
        return self.rate_from_gain(gain, bandwidth, power, noise_density), gain
