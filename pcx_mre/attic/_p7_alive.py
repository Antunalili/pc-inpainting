import os
import subprocess
import time

out = []
p = '_p7_grid.json'
if os.path.exists(p):
    out.append('json mtime %.1f  size %d  now %.1f  age %.0fs'
               % (os.path.getmtime(p), os.path.getsize(p), time.time(),
                  time.time() - os.path.getmtime(p)))
for name in ('_p7_grid.log', '_p7_grid.err'):
    if os.path.exists(name):
        out.append('%s size %d mtime %.1f age %.0fs'
                   % (name, os.path.getsize(name), os.path.getmtime(name),
                      time.time() - os.path.getmtime(name)))
        with open(name, 'r', errors='replace') as f:
            lines = f.read().strip().splitlines()
        out.extend('  | ' + s for s in lines[-6:])

try:
    r = subprocess.run(['tasklist', '/FI', 'PID eq 62252'],
                       capture_output=True, text=True, timeout=20)
    out.append(r.stdout.strip())
except Exception as e:
    out.append('tasklist failed: %r' % (e,))

with open('_alive.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out) + '\n')
