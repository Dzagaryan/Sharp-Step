"""Fetch the public author's checkpoint and independently compare it to the Git blob hash."""
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import Request,urlopen
HERE=Path(__file__).resolve().parent
REV='59ab3ef8d17b48c2c0bdd9d389ceb1d5bd5e99a7'
REPO='hmyang0727/GyroDeblurNet'
NAME='ckpt_gyroblur_synth_epoch_300.pt'
def obtain():
    api=f'https://api.github.com/repos/{REPO}/contents/{NAME}?ref={REV}'
    with urlopen(Request(api,headers={'Accept':'application/vnd.github+json','User-Agent':'SharpStep-research-comparison'}),timeout=20) as f:
        meta=json.load(f)
    assert meta['name']==NAME and meta['type']=='file'
    size=int(meta['size']);expected=meta['sha']
    assert size>1_000_000 and len(expected)==40
    out=HERE/NAME
    tmp=None
    try:
        if not out.exists():
            url=f'https://raw.githubusercontent.com/{REPO}/{REV}/{NAME}'
            with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as f:
                tmp=Path(f.name)
                with urlopen(Request(url,headers={'User-Agent':'SharpStep-research-comparison'}),timeout=120) as src:
                    while chunk:=src.read(1024*1024):f.write(chunk)
        src=tmp if tmp is not None else out
        assert src.stat().st_size==size
        git=hashlib.sha1(f'blob {size}\0'.encode());sha=hashlib.sha256()
        with src.open('rb') as f:
            while chunk:=f.read(1024*1024):
                git.update(chunk);sha.update(chunk)
        assert git.hexdigest()==expected,'file differs from the official Git blob'
        if tmp is not None:tmp.replace(out)
        manifest=dict(repo=REPO,revision=REV,file=NAME,bytes=size,git_blob_sha1=expected,sha256=sha.hexdigest(),metadata_url=api)
        (HERE/'checkpoint-provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(manifest)
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()
if __name__=='__main__':obtain()
