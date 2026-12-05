import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def score(v,a,field):return v['stages']['primary']['arms'][a]['post'][field]['window_mean']
def number(x):return '—' if x is None else f'{x:.3f}'
def main():
    rows=[json.loads(p.read_text()) for p in sorted((R/'pairs').glob('*.json'))];assert len(rows)==12
    paired=[];scopes={}
    for v in rows:
        st=v['stages']['primary'];cov=st['coverage'];ph=v['photo'];p0=ph['P0']['primary']['post'];m0=ph['M0']['primary']['post']
        for mode in ('raw','post'):
            if v['identical_prefix_frames']:
                assert ph['P0']['equal_prefix'][mode]==ph['M0']['equal_prefix'][mode]
        paired.append(dict(route=v['rid'],material=v['kind'],prefix=v['identical_prefix_frames'],first_pose_diff=v['first_pose_divergence_s'],
                           first_body_tick=v['first_distinct_body_tick'],initial=cov['initial'],visible=cov['common_visible'],sharp=cov['common_sharp'],
                           windows=cov['supported_windows'],epe_P=score(v,'P0','epe'),epe_M=score(v,'M0','epe'),ret_P=score(v,'P0','retention'),ret_M=score(v,'M0','retention'),
                           all_epe_P=score(v,'P0','all_epe'),all_epe_M=score(v,'M0','all_epe'),full_P=p0['full'],full_M=m0['full'],crop_P=p0['crop8'],crop_M=m0['crop8'],
                           motor_P=ph['P0']['motor_received'],motor_M=ph['M0']['motor_received'],
                           motor_windows_P=ph['P0']['full_motor_windows'],motor_windows_M=ph['M0']['full_motor_windows']))
    for scope in ['all','red','green','none']:
        items=[r for r in paired if scope=='all' or r['material']==scope]
        info={}
        for k,x,y,sign in [('epe','epe_M','epe_P',-1),('retention','ret_M','ret_P',1),('psnr_full','full_M','full_P',1),('psnr_crop','crop_M','crop_P',1)]:
            by={}
            for r in items:
                if r[x] is not None and r[y] is not None:by.setdefault(r['route'],[]).append(sign*(r[x]-r[y]))
            rmeans={r:float(np.mean(vals)) for r,vals in by.items()}
            info[k]=dict(route_values=rmeans,mean_gain=float(np.mean(list(rmeans.values()))) if rmeans else None)
        scopes[scope]=info
    sets={k:sum(r[k] for r in paired) for k in ('initial','visible','sharp','windows','motor_P','motor_M','motor_windows_P','motor_windows_M')};sets['identical_prefixes']=sum(r['prefix'] for r in paired)
    out=dict(pairs=paired,scopes=scopes,coverage=sets)
    (R/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    g=scopes['all'];lines=['# Сохраняется ли качество RGB при более раннем распознавании цвета','',
        f"На четырёх новых состояниях Go2 и трёх внешних вариантах сравниваются два датчика направления: P0 по чистому цвету и M0 с обнаружением смеси. Обе головы получают одинаковую физическую GS8 в общем центре с одинаковым Photon. На {sets['sharp']} неподвижных общих ближних опорах в {sets['windows']}/60 основных 12-кадровых окон средний выигрыш M0 по EPE составил {number(g['epe']['mean_gain'])} экв. px192, изменение удержания {100*g['retention']['mean_gain']:+.2f} п.п., полного/crop8 PSNR {g['psnr_full']['mean_gain']:+.3f}/{g['psnr_crop']['mean_gain']:+.3f} дБ. Каждый физический старт имеет равный вес. Эти разности относятся к фактически пройденным траекториям после смены моторной команды. [Регистрация](REGISTRATION.md)",'',
        f"Во всех {sets['identical_prefixes']} парах кадров до первого физического расхождения RAW, Photon и резкий эталон совпали побайтно. Для P0 в моторных квитанциях совпали {sets['motor_P']}/864 кадров, для M0 {sets['motor_M']}/864. Число целиком потреблённых основных 12-кадровых окон {sets['motor_windows_P']}/60 и {sets['motor_windows_M']}/60. Внешняя физическая метка в каждом варианте прошла одну траекторию при обоих регуляторах. [Исходные измерения привода](../north-star-mixed-material-native-dev-v1/REGISTRATION.md)",'',
        '| Старт / материал | Полный равный префикс, из 72 | Общие кандидаты → видимы → резкие / окна | EPE P0 / M0 | Удержание P0 / M0 | PSNR full P0 / M0 | PSNR crop8 P0 / M0 |','|---|---:|---:|---:|---:|---:|---:|']
    for x in paired:
        lines.append(f"| {x['route']} {x['material']} | {x['prefix']} | {x['initial']} → {x['visible']} → {x['sharp']} / {x['windows']} | {number(x['epe_P'])} / {number(x['epe_M'])} | {number(x['ret_P'])} / {number(x['ret_M'])} | {x['full_P']:.2f} / {x['full_M']:.2f} | {x['crop_P']:.2f} / {x['crop_M']:.2f} |")
    lines+=['','Основной видеоинтервал — первые 60 кадров, 12 в хвосте учитываются в отдельной таблице JSON каждой пары. Резкий опорный кадр строится на реальной собственной физической позе и с измеренным в USD материалом. Жёсткую точку статического объекта задаёт резкий первый кадр P0; для включения она должна оставаться видимой и выдерживать эталонный LK на обоих резких трактах все 12 кадров. Статический знаменатель исключает собственные точки движущейся цели ID 3. Альтернативная оценка с потерей видимости штрафует её EPE=2 и retention=0. Отличие полных траекторий может начинаться ещё до смены материала из-за разных физических тактов приёма RGB. Эффект самой цветовой процедуры на физическое действие проверен в отдельном моторном отчёте. [Покрытие и разности по каждому старту](results.json) · [Воспроизведение](reproduce.sh)']
    (R/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
