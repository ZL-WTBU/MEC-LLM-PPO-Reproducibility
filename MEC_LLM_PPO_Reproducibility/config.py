"""MEC V2 reference parameters (SI units unless stated otherwise).

The reference values originate from the supplied project. V2 explicitly adds
server energy and reservation-cost terms and fixes reward scaling. Such changes
require retraining; legacy weights are NOT V2 results.
"""
NUM_USERS = 10
NUM_STEPS = 500
TIME_SLOT = 0.1                         # s
AREA_WIDTH = AREA_HEIGHT = 500.0       # m
MEC_X = MEC_Y = 250.0                  # m
MIN_SPEED, MAX_SPEED = 1.0, 5.0        # m/s
TOTAL_BANDWIDTH = 20e6                # Hz
MAX_POWER = 0.2                        # W
DEFAULT_POWER = 0.1                   # W
NOISE_DENSITY = 1e-17                 # W/Hz
PATH_LOSS_EXPONENT = 3.5
REFERENCE_DISTANCE = 1.0               # m
EDGE_CPU_CAPACITY = 20e9              # cycles/s
LOCAL_CPU_MIN, LOCAL_CPU_MAX = 0.5e9, 1.5e9  # cycles/s
CPU_KAPPA = 1e-28                     # J/(cycle*(cycles/s)^2)
EDGE_CPU_KAPPA = 1e-29                # same unit; explicit V2 assumption
MIN_TASK_DATA, MAX_TASK_DATA = 0.5e6, 2e6       # bytes (not bits)
MIN_TASK_CYCLES, MAX_TASK_CYCLES = 0.2e9, 0.8e9 # cycles
ARRIVAL_LOW, ARRIVAL_NORMAL, ARRIVAL_HIGH = 0.10, 0.20, 0.50
LOAD_STAGE_1, LOAD_STAGE_2, LOAD_STAGE_3, LOAD_STAGE_4 = 100, 200, 300, 400
DEFAULT_OFFLOAD_RATIO = 0.5
RANDOM_SEED = 42
# Explicit reward weights; each term is stated in environment documentation.
ALPHA_DELAY = 1.0                   # 1/s times estimated completion time (s)
BETA_ENERGY = 0.1                   # 1/J times per-user consumed energy (J)
GAMMA_QUEUE = 0.1                   # 1/Gcycle times pending compute workload (Gcycles)
DELTA_QUEUE_GROWTH = 0.5            # 1/Gcycle times positive edge backlog growth
ETA_BANDWIDTH_RESERVATION = 0.01    # normalized reserved wireless bandwidth
ETA_EDGE_CPU_RESERVATION = 0.01     # normalized reserved edge CPU capacity
MAX_DELAY_PROXY_S = 30.0           # clipping only for dense reward, not observed completion time
