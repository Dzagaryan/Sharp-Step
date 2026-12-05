from pathlib import Path
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"fast-restoration"))
from processor import Fixed,FastRestore
def main():
    torch.set_num_threads(1)
    model=FastRestore().eval()
    weight=HERE/"weights/train/clean.pt"
    model.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"))
    frozen=Fixed(model,"video").eval().to(memory_format=torch.channels_last)
    x=torch.zeros((1,9,216,384)).contiguous(memory_format=torch.channels_last)
    fold=json.loads((HERE/"folds.json").read_text())
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)/"portable";root.mkdir()
        for f in ("__init__.py","history.py","runtime.py","photon.cpp","README.md"):
            shutil.copyfile(BASE/"fast-restoration/portable"/f,root/f)
        note=root/"README.md"
        note.write_text(note.read_text()+'\nЭта отдельная модель адаптирована на четырёх движущихся HDR-площадках ANYmal с контролируемой добавкой шума. Список обучающих площадок и проверочных миссий находится в calibration.json. Исходная камера выдаёт обработанный JPEG; уровни шума в изученном эксперименте задавались программно. На естественно неподвижных участках со слабым собственным шумом сохранение входного снимка давало более точный цвет.\n')
        (root/"calibration.json").write_text(json.dumps(dict(training=fold["train"],other_sites=fold["holdout"],
            tested_doses=[[50,20],[200,12],[1000,8]],model_sha256=hashlib.sha256(weight.read_bytes()).hexdigest()),indent=2)+"\n")
        with torch.inference_mode():
            torch.jit.trace(frozen,(x,x[:,6:9],torch.zeros(1,2))).save(str(root/"video.pt"))
        with tarfile.open(HERE/"sharpstep-camera-calibrated-video.tar.gz","w:gz") as ar:
            for f in sorted(root.iterdir()):
                ar.add(f,arcname="portable/"+f.name,recursive=False)
if __name__=="__main__":
    main()
