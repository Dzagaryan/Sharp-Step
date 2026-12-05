from pathlib import Path
import json,time,subprocess,sys
D=Path(__file__).resolve().parent
while not (D/'GATE.json').is_file():time.sleep(.4)
if not json.loads((D/'GATE.json').read_text())['passed']:print('Stop at fixed validation gate.');raise SystemExit(0)
for script,name in [('labels.py','labels'),('replay_fast.py','replay'),('evaluate_fast.py','evaluate')]:
    with (D/(name+'-test.log')).open('wb') as out:
        subprocess.run([sys.executable,'-B',str(D/script),'test'],stdout=out,stderr=subprocess.STDOUT,check=True)
