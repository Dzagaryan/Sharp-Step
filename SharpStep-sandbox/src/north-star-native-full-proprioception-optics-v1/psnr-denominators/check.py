"""Cross-check each processed frame against the two independently rendered references."""
import json,sys,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from score import load,ARMS,SRC
def read(p):return json.loads(p.read_text())
def pair(arg):
    rid,a,cpu=arg;os.sched_setaffinity(0,{cpu});v=load(rid,a);m=read(SRC/'scores'/f'{rid}-{a}.json');published=read(R.parent/(rid+'.json'))['photo'][a]
    delta={};out={}
    for src,k in [('full','full'),('crop8','crop')]:
        native=np.array([f[k] for f in m['frames']]);own=np.array(v['geom']['photo']['post'][src])
        sharp=v['sharp'];rgb=v['rgb']
        if src=='crop8':rgb=rgb[:,8:-8,8:-8];sharp=sharp[:,8:-8,8:-8]
        errors=rgb.astype('i2')-sharp.astype('i2')
        raw=-10*np.log10((errors.astype('f8')**2).mean(axis=(1,2,3))/255**2)
        assert len(native)==len(own)==len(raw)==72
        err=np.maximum(abs(native-raw),abs(own-raw));delta[src]=float(err.max())
        assert delta[src]<1e-12
        out[src]=dict(first60=float(raw[:60].mean()),tail12=float(raw[60:].mean()),all72=float(raw.mean()))
        for split,z in [('primary','first60'),('tail','tail12')]:assert abs(out[src][z]-published[split][src])<1e-12
        assert abs((60*out[src]['first60']+12*out[src]['tail12'])/72-out[src]['all72'])<1e-12
    return dict(start=rid,arm=a,n=72,max_frame_delta_db=delta,windows=out)
def main():
    args=[(r,a,[27,29][i%2]) for i,(r,a) in enumerate((r,a) for r in ('anticipate-01','anticipate-04') for a in ARMS)]
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(pair,args))
    common={a:{k:{w:float(np.mean([r['windows'][k][w] for r in rows if r['arm']==a])) for w in ('first60','tail12','all72')} for k in ('full','crop8')} for a in ARMS}
    maximum=max(max(r['max_frame_delta_db'].values()) for r in rows)
    z=dict(total_native_cases=len(rows),full_frames=sum(r['n'] for r in rows),per_frame_checks=sum(r['n'] for r in rows)*2,max_absolute_error_db=maximum,rows=rows,aggregate=common)
    (R/'results.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    lines=['# Сверка знаменателей PSNR в восьми нативных проездах','',
      f"В нашей основной таблице PSNR усреднён по первым 60 кадрам каждого старта, то есть по 120 значениям на голову. В сводной таблице владельца привода PSNR усреднён по всем 72 кадрам на старт, то есть по 144 значениям на голову. Проверены все 8×72 кадра и оба пространственных окна. Максимальное расхождение двух независимых покадровых реализаций и прямого пересчёта из RAW-архива выходного Photon с полным резким рендером составляет {maximum:.3g} дБ. Обе опубликованные цифры для RQ воспроизведены; изменение относится к разному составу действительных кадров. [Основные 60 и отдельный хвост](../README.md) · [Все 72 у владельца физики](../../north-star-native-full-proprioception-dev-v1/README.md)",'',
      '| Голова | 0–59: full / crop8, дБ (120 кадров) | 60–71: full / crop8, дБ (24 кадра) | 0–71: full / crop8, дБ (144 кадра) |','|---|---:|---:|---:|']
    for a in ('RQ','RSfull','RSfullQ','RS'):
        x=common[a];lines.append('| '+a+' | '+' | '.join(f"{x['full'][w]:.3f} / {x['crop8'][w]:.3f}" for w in ('first60','tail12','all72'))+' |')
    lines+=['','PSNR каждого полноразмерного кадра вычислен как 10 log₁₀(255²/MSE). Crop8 удаляет восемь пикселей с каждой стороны. Последующее усреднение проводится по кадрам и равновесным стартам. Полные 72 равны (60×основные+12×хвост)/72. Хвост входит ровно один раз. Эта записка добавлена после подписи исходных таблиц; их данные и контрольные суммы сохраняются. [Покадровая сверка](results.json)']
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
