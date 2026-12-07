"""Verify direct robot use whenever each registered selector's validation is complete."""
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    for recipe in ('two__prompt','two__usr','one__spectrum'):
        folder=HERE/'signal-location'/recipe
        if (folder/'packet-replay-cpu.json').exists():continue
        while not (folder/'regions.csv').exists():time.sleep(8)
        with (folder/'packet-replay.log').open('a') as log:
            subprocess.run([sys.executable,'-Bu','location_restore.py','--recipe',recipe,'--verify','--device','cpu'],
                           cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
