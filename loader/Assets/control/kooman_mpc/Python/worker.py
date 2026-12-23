"""One transient state per controller tick. No telemetry is retained."""
import sys
import json
from pathlib import Path
from control import Cycle
from koopman import models

if __name__=='__main__':
    cycle=Cycle(models(sys.argv[1],Path(__file__).resolve().parents[1]/'Models'))
    print('ready',flush=True)
    for line in sys.stdin:
        print(json.dumps(cycle.update(json.loads(line)['state']),allow_nan=False),flush=True)
