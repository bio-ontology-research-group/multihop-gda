"""Write durable local health observations without reading scores or sending messages."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
receipt = Path(sys.argv[2])
launch = json.loads(receipt.read_text())
assert root == Path(launch['output'])
assert hashlib.sha256(Path(launch['config']).read_bytes()).hexdigest() == launch['config_sha256']
for _ in range(11520):
    state = json.loads((root / 'STATE.json').read_text()) if (root / 'STATE.json').exists() else None
    done = root / 'DONE.json'
    attention = root / 'ATTENTION.json'
    try:
        os.kill(launch['pid'], 0)
        alive = True
    except ProcessLookupError:
        alive = False
    health = {'observed_at': time.time(), 'pid': launch['pid'], 'alive': alive, 'state': state, 'producer_done': done.exists(), 'attention': attention.exists(), 'user_messages_sent': 0, 'independently_accepted': False}
    temp = root / 'HEALTH.tmp'
    temp.write_text(json.dumps(health, indent=2) + '\n')
    temp.replace(root / 'HEALTH.json')
    if done.exists() or attention.exists() or not alive:
        break
    time.sleep(30)
