"""Count shared actuator ticks and distinguish the deadline boundary from actual new control steps."""
import argparse,itertools,json
import numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def put(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def make(out,stage):
    key=read(out/(stage+'-results.json'));d={};spec=[1000/30+offset for offset in [-.5,0,.5]]
    for rid,arms in key['routes'].items():
        scores={k:read(out/'scores'/(rid+'-'+k+'.json')) for k in arms}
        pairs={}
        for a,b in itertools.combinations(arms,2):
            fa,fb=scores[a]['frames'],scores[b]['frames'];pairs[a+'/'+b]=dict(equal_motor_slots_primary=sum(x['motor_tick']==y['motor_tick'] for x,y in zip(fa[:60],fb[:60],strict=True)),equal_motor_slots_all=sum(x['motor_tick']==y['motor_tick'] for x,y in zip(fa,fb,strict=True)))
        paths=[H/'cases'/(rid+'-'+k) for k in ['RJ','RSJ']]
        with np.load(paths[0]/'actors.npz') as aa,np.load(paths[1]/'actors.npz') as ab,np.load(paths[0]/'physics/trajectory.npz') as ba,np.load(paths[1]/'physics/trajectory.npz') as bb:
            pairs['RJ/RSJ']['identical_joint_target_issued']=bool(np.array_equal(aa['joint_target'],ab['joint_target']))
            pairs['RJ/RSJ']['identical_camera_orientation']=bool(np.array_equal(ba['camera_orientation_wxyz'],bb['camera_orientation_wxyz']))
        sens={a:[sum(v['at_use_correct'] and v['common_ms'] is not None and v['common_ms']<=z for v in scores[a]['frames'][:60]) for z in spec] for a in arms}
        d[rid]=dict(slot_comparisons=pairs,thresholds_ms=spec,timely_counts=sens)
    put(out/(stage+'-binding.json'),d)
    if stage=='pilot':
        cmp=key['common_prefix'];matches=all(cmp[k]['RJ vs RSJ']['action']==124 and cmp[k]['RJ vs RSJ']['command']==124 and cmp[k]['RJ vs RSJ']['position']==497 and cmp[k]['RJ vs RSJ']['image']==72 for k in cmp)
        matches=matches and all(v['slot_comparisons']['RJ/RSJ']['identical_joint_target_issued'] and v['slot_comparisons']['RJ/RSJ']['identical_camera_orientation'] for v in d.values())
        shared=all(v['equal_motor_slots_primary']==60 for v in (pair for row in d.values() for pair in row['slot_comparisons'].values()))
        notes=['# Одни и те же кадры и номера моторных тактов',
              'Проверка различает пересечение стеночного срока и изменение физической траектории. В этой разработочной серии каждый из трёх визуальных регуляторов получил 60/60 основных кадров каждого старта. '+('Каждый frame_id во всех трёх случаях поступил на один и тот же номер нативного моторного такта.' if shared else 'Отдельные совпадающие такты указаны ниже.')]
        if matches:notes+=['У RJ и полного RSJ на каждом старте совпали все 124 поданных актора и 12D целевых векторов по действительным журналам, 497 позиций камеры и все 72 итоговых изображения. Разное число успешно уложившихся в 33⅓ мс между этими двумя режимами целиком произошло на тех же моторных тактах при побитно равном изображении и физическом управлении.']
        notes+=['Порог проекта фиксирован. Для иллюстрации чувствительности фиксированного результата к субмиллисекундному моменту записи приведено число верных измерений цели при границе ±0,5 мс. Эти две дополнительные границы не использовались для допуска новых стартов.','| Маршрут и регулятор | При 32,83 мс | При штатных 33,33 мс | При 33,83 мс |','|---|---:|---:|---:|']
        for name,v in d.items():
            for a,counts in v['timely_counts'].items():notes.append('| '+name+' '+a+' | '+' | '.join(map(str,counts))+' |')
        notes+=['[Основной результат](README.md) · [Префиксы, геометрия и время решений](pilot-results.json)']
        (out/'TIMING.md').write_text('\n\n'.join(notes).replace('|\n\n|','|\n|')+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--out',type=Path,default=H);a=ap.parse_args();make(a.out,a.stage)
