"""Run all second-round training batches sequentially. Run this file in VS Code."""
import ctypes
import datetime
import os
from pathlib import Path
import subprocess
import sys
from launcher_common import setup

ROOT = setup()
STAGES = ['12_round2_train_students.py', '13_round2_train_ppo.py',
          '14_round2_rule_student.py', '16_round2_train_baselines.py']


def main():
    os.environ['MEC_MINIMAL_STORAGE'] = '1'
    os.environ['MEC_SKIP_COMPLETED'] = '1'
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['PYTHONUNBUFFERED'] = '1'
    # Prevent idle sleep while this process is running. Closing the lid may
    # still sleep according to the user's Windows power settings.
    kernel = ctypes.windll.kernel32 if os.name == 'nt' else None
    if kernel:
        kernel.SetThreadExecutionState(0x80000001)
    out = ROOT / 'outputs/round2_overnight'
    out.mkdir(parents=True, exist_ok=True)
    log = out / ('night_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.log')
    try:
        with log.open('w', encoding='utf-8') as handle:
            for script in STAGES:
                message = f'{datetime.datetime.now().isoformat()} START {script}'
                print(message, flush=True)
                handle.write(message + '\n')
                handle.flush()
                process = subprocess.Popen([sys.executable, '-u', str(ROOT / script)],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace')
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        handle.write(line)
                        handle.flush()
                    code = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    process.wait()
                    raise
                if code:
                    raise RuntimeError(f'{script} failed (exit {code}). See {log}')
                handle.write(f'DONE {script}\n')
                handle.flush()
            print('ALL TRAINING BATCHES COMPLETED', flush=True)
    finally:
        if kernel:
            kernel.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
