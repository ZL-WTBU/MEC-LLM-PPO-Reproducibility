"""Evaluate second-round controls over three reported workloads."""
from launcher_common import setup, execute
setup()
execute('09_round2_diagnostics', [
    '--scenarios', 'compute_inference_surge', 'rush_double_peak', 'flash_crowd_recovery',
    '--eval-seeds', '1601', '1602', '1603', '1604', '1605'])
