"""Windows/VS Code friendly launch helpers. No implicit API calls or model overwrite."""
from __future__ import annotations
from pathlib import Path
import os,sys,subprocess,datetime
ROOT=Path(__file__).resolve().parent

def setup():
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    return ROOT

def new_output(prefix):
    base=ROOT/'outputs';base.mkdir(exist_ok=True)
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=base/f'{prefix}_{stamp}';out.mkdir()
    return out

def execute(module,args):
    setup()
    command=[sys.executable,'-u','-m',module,*[str(a) for a in args]]
    print('RUN', ' '.join(command),flush=True)
    return subprocess.run(command,cwd=ROOT,check=True).returncode
