"""Re-audit teacher log/token evidence without cloud requests; optional CPU benchmark."""
import argparse
from launcher_common import setup,new_output,execute
setup();p=argparse.ArgumentParser();p.add_argument('--benchmark',action='store_true');p.add_argument('--out',default=None);a=p.parse_args()
out=a.out or str(new_output('overhead_audit'))
for stage in (['audit','training-time']+(['benchmark','report'] if a.benchmark else [])):
    execute('semantic.overhead_v258',['--stage',stage,'--out',out])
print('AUDIT_OUTPUT:',out)
if not a.benchmark:print('NOTE: CPU inference report requires --benchmark and SB3. Only teacher token audit and training-time file analysis were run.')
