from copy import copy
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import datetime
import os
import shutil

work=Path(__file__).parent
root=Path('/home/robotics/humanoid_ws')
exports=root/'exports'
zipname='SharpStep-deblur-compact-v1.zip'
pdfname='SharpStep-deblur-report-2026-12-02.pdf'
expanded=exports/zipname[:-4]
zipfile=exports/zipname
manifest='SHA256SUMS'
prefix='projects/SharpStep-sandbox/runs/'
run='turn-deblur-author-comparison-20261202/'
base='go2-published-baselines.uqFOEQkd/'
forecast='sharpstep-campaign-20261128/forecast-confirm/'
dynamics='sharpstep-campaign-20261128/dynamics-baseline/'
added=[
    *(run+n for n in ('scores.csv','result.json','protocol.json','score.py','summarize_csv.py','render_figure.py','figure.json')),
    *(base+n for n in ('published.py','DeepGyro/preprocess/utils.py','protocol.json','finetune-protocol.json','comparisons.json','frame-scores.csv')),
    *(forecast+n for n in ('PROTOCOL.md','frames.csv','family-effects.csv','results.json')),
    *(dynamics+n for n in ('README.md','PROTOCOL.md','family-results.csv')),
    'north-star-preview-shape-confirm-v1/results.json',
    'sharpstep-campaign-20261130/twist-transfer/results.json',
]
extras={prefix+n:(root/(prefix+n)) for n in added}
pdf=(work/'final.pdf').read_bytes()
old_pdf_hash='fbffffc7984f37820a87aeec14755ebf2edcf33d807b73b2532bad9111c1865f'
old_html_hash='419e5a888d044cd11ff4ac683e471099161792ffb3e10a7aa221ce24db78f6af'
def digest(path):
    with path.open('rb') as src: return hash_stream(src)
def hash_stream(src):
    h=sha256()
    for b in iter(lambda:src.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def decode_manifest(blob):
    items={}
    for line in blob.decode().splitlines():
        val,name=line.split('  ',1)
        assert len(val)==64 and name not in items
        items[name]=val
    return items
def atomic_blob(dest, blob, mode):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as t:
        temp=Path(t.name)
        try:
            t.write(blob); t.flush(); os.fchmod(t.fileno(),mode); os.fsync(t.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,dest)

assert digest(exports/pdfname)==old_pdf_hash
assert digest(exports/'experiments.html')==old_html_hash
old_zip_hash=(exports/(zipname+'.sha256')).read_text().split()[0]
assert digest(zipfile)==old_zip_hash
with TemporaryDirectory(prefix='.sharpstep-report-',dir=exports) as tmp:
    temp=Path(tmp); newz=temp/zipname
    with ZipFile(zipfile) as old:
        old_manifest=old.read(manifest)
        oldhashes=decode_manifest(old_manifest)
        assert list(sorted(oldhashes))==list(sorted(set(old.namelist())-{manifest}))
        assert oldhashes[pdfname]==old_pdf_hash
        assert not extras.keys() & oldhashes.keys()
        readme=old.read('README.md').decode().rstrip()
        readme=readme.replace('Для опубликованных конкурентов и физического переноса оставлены оригинальные отчёты. Подробный электронный реестр вложен в PDF.',
                             'В PDF вложены полный электронный каталог экспериментов и покадровая таблица для прямого сравнения на 54 кадрах.')
        readme+='''
   
## Как проверить таблицы и рисунок отчёта

Из корня архива первые две команды ниже пересчитывают парные средние и интервалы из 54 покадровых строк с помощью стандартного Python. Третья команда заново обрабатывает один кадр весами SharpStep и сохраняет четыре вида кадра, увеличенные участки и их хеши. Для рисунка нужна среда нейросетевого опыта.

    cd projects/SharpStep-sandbox/runs/turn-deblur-author-comparison-20261202
    python summarize_csv.py
    python render_figure.py figure-output

В том же каталоге scores.csv содержит идентификатор каждой экспозиции, SHA-256 исходных RGB и PSNR. protocol.json фиксирует входы и контрольные суммы весов. result.json содержит парные интервалы для сравнения с калиброванным SharpStep. Скрипт score.py выполняет прямой прогон внешних сетей. Для самостоятельного прогона двух авторских сетей положите DeepBlind.hdf5 и DeepGyro.hdf5 из [репозитория авторов](https://github.com/jannemus/DeepGyro) в соседний каталог go2-published-baselines.uqFOEQkd, установите h5py и запустите в каталоге эксперимента:

    python score.py --public-only --output-dir public-check

Для дополнительной строки DeepGyro-Go2 требуется локальный дообученный файл DeepGyro-Go2.pt из полной поставки в том же каталоге весов. Команда python score.py --output-dir full-check повторяет все три внешних метода. Веса этих соперников поставляются отдельно. Для пересчёта статистики, обучения основной схемы SharpStep и воспроизведения рисунка все соответствующие проектные данные и веса есть в этом ZIP.

Результаты 108 отдельных экспозиций с быстрой IMU находятся в sharpstep-campaign-20261128/forecast-confirm. Сравнение прежней сети на 48 стартах и интервалы для разных затворов приведены в go2-published-baselines.uqFOEQkd/comparisons.json и frame-scores.csv. Каталоги указаны относительно projects/SharpStep-sandbox/runs. Полевые записи и изображения дополнительной серии с построчным считыванием распространяются в полной поставке.
'''
        readme=readme.replace('первые две команды ниже пересчитывают','перейдите в каталог опыта. Вторая команда пересчитывает')
        readme=readme.replace('установите h5py и запустите в каталоге эксперимента:', 'добавьте h5py в среду опыта и запустите команду в каталоге эксперимента.')
        changes={pdfname:pdf,'README.md':readme.encode()}
        for name,path in extras.items(): changes[name]=path.read_bytes()
        newhashes=oldhashes.copy()
        for name,data in changes.items(): newhashes[name]=sha256(data).hexdigest()
        newmanifest=''.join(v+'  '+n+'\n' for n,v in newhashes.items()).encode()
        with ZipFile(newz,'w',allowZip64=True) as new:
            new.comment=old.comment
            for info in old.infolist():
                name=info.filename
                if name==manifest: continue
                meta=copy(info)
                if name in changes:
                    assert sha256(old.read(name)).hexdigest()==oldhashes[name]
                    new.writestr(meta,changes[name])
                    continue
                h=sha256()
                with old.open(name) as src,new.open(meta,'w') as dst:
                    for part in iter(lambda:src.read(1024*1024),b''):
                        h.update(part);dst.write(part)
                assert h.hexdigest()==oldhashes[name],name
            for name in extras:
                meta=ZipInfo.from_file(extras[name],name)
                meta.compress_type=ZIP_DEFLATED
                new.writestr(meta,changes[name],compresslevel=7)
            new.writestr(copy(old.getinfo(manifest)),newmanifest)
    with ZipFile(newz) as new:
        assert len(new.infolist())==len(newhashes)+1==len(set(new.namelist()))
        assert decode_manifest(new.read(manifest))==newhashes
        for name,want in newhashes.items():
            with new.open(name) as src: assert hash_stream(src)==want,name
        assert new.read(pdfname)==pdf
    newhash=digest(newz)
    (temp/(zipname+'.sha256')).write_text(newhash+'  '+zipname+'\n')
    assert digest(exports/pdfname)==old_pdf_hash
    assert digest(exports/'experiments.html')==old_html_hash
    assert (exports/(zipname+'.sha256')).read_text().split()[0]==old_zip_hash
    # Compare existing expanded files before updating that view of the same bundle.
    if expanded.is_dir():
        assert (expanded/manifest).read_bytes()==old_manifest
        for name,blob in changes.items():
            path=expanded/name
            if name in oldhashes:
                assert digest(path)==oldhashes[name],path
            elif path.exists():
                assert path.read_bytes()==blob,path
    atomic_blob(exports/pdfname,pdf,0o664)
    atomic_blob(exports/'experiments.html',(work/'experiments.html').read_bytes(),0o664)
    os.chmod(newz,0o664)
    os.replace(newz,zipfile)
    os.chmod(temp/(zipname+'.sha256'),0o664)
    os.replace(temp/(zipname+'.sha256'),exports/(zipname+'.sha256'))
    if expanded.is_dir():
        for name,data in changes.items():
            path=expanded/name
            mode=path.stat().st_mode & 0o777 if path.exists() else 0o600
            atomic_blob(path,data,mode)
        atomic_blob(expanded/manifest,newmanifest,0o600)
    print('ZIP',zipfile.stat().st_size,newhash,'PDF',len(pdf),sha256(pdf).hexdigest(),'payloads',len(newhashes),'preserved',len(oldhashes)-2)
