"""Reproduce the four controlled recipes on robot packets when their frame scores are complete."""
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    for dirname,recipes in [('exemplar-projection',('ordinary','distilled')),('exemplar-history',('decoded','actual'))]:
        root=HERE/dirname
        while not (root/'validation-gains.csv').is_file():time.sleep(10)
        for recipe in recipes:
            if (root/('packet-replay-'+recipe+'.json')).is_file():continue
            while True:
                available=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if available>=2500:break
                time.sleep(10)
            with (root/('packet-replay-'+recipe+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-Bu','exemplar_restore.py','--recipe',recipe,'--verify'],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
