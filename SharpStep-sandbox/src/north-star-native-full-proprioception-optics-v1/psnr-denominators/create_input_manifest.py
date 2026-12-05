"""Select frame inputs by their hashes in the two already signed upstream manifests."""
from pathlib import Path
from hashlib import sha256
import os
R=Path(__file__).resolve().parent
OPT=R.parent
NATIVE=OPT.parent/'north-star-native-full-proprioception-dev-v1'
def digest(p):return sha256(p.read_bytes()).hexdigest()
def entries(p):return {name:h for h,name in (s.split('  ',1) for s in p.read_text().splitlines())}
def render():
    assert digest(OPT/'completed.sha256')=='e0946c6ce87cdf575ce13d8f9362901d28e38727afa628d9e98ad31f6b9de9b0'
    assert digest(NATIVE/'completed.sha256')=='3f5a00ed7078ce90a57ad296d41109de4f3663b3336b46c3dff2b930d4a482f0'
    summaries=entries(OPT/'completed.sha256');native=entries(NATIVE/'completed.sha256')
    assert digest(OPT/'inputs.sha256')==summaries['inputs.sha256']
    frame_list=entries(OPT/'inputs.sha256')
    files={os.path.relpath((OPT/p).resolve(),R):h for p,h in frame_list.items()}
    for n,h in native.items():
        if n.startswith('scores/'):files[os.path.relpath(NATIVE/n,R)]=h
    assert len(frame_list)==67 and sum(k.startswith('scores/') for k in native)==8 and len(files)==75
    return ''.join(h+'  '+n+'\n' for n,h in sorted(files.items()))
if __name__=='__main__':(R/'frame-inputs.sha256').write_text(render())
