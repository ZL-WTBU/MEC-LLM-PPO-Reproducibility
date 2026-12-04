"""Evaluate a predeclared low-load, mixed-task recovery scenario."""
from launcher_common import setup
setup()
from semantic.peak_scenarios_v254 import SCENARIOS
SCENARIOS['round2_low_load_recovery'] = {
    'description': 'Low offered load with a finite mild burst; feasibility checked from observed queues',
    'schedule': ((0, 0.02), (100, 0.08), (200, 0.02)),
    'mix': {'reference': 0.4, 'video': 0.3, 'inference': 0.3},
    'noise': 1.0,
    'holdout': True,
}
import importlib
import sys
diagnostics = importlib.import_module('09_round2_diagnostics')
sys.argv = [sys.argv[0], '--scenarios', 'round2_low_load_recovery',
            '--eval-seeds', '1601', '1602', '1603', '1604', '1605']
diagnostics.main()
