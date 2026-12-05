"""Opened only after all registered files exist, using signed predictions and each actual RGB-to-motor acknowledgment."""
from pathlib import Path
import json,subprocess,numpy as np
R=Path(__file__).resolve().parent;SRC=R.parent/'north-star-mixed-material-phase-confirm-v1'
read=lambda p:json.loads(p.read_text())
def info(path,sign,cue,first_any,first_full):
    witness=read(path/'material-witness.json');assert abs(witness['native_s']-cue)<1e-9
    ev=read(path/'events.json')
    with np.load(path/'vision/frames.npz') as z:
        tt=z['subframe_s'];counts=np.sum(tt>=cue-1e-12,axis=1)
    assert int(np.flatnonzero(counts>0)[0])==first_any and int(np.flatnonzero(counts==24)[0])==first_full
    active=next((a for a in ev['acts'] if a['signal_active']),None)
    def earliest(i):
        p=next((a for a in ev['acts'] if a['selected'] is not None and a['selected']>=i),None)
        return 300 if p is None else min(300.,1000*(p['tick']/50-cue))
    source=active['selected'] if active else None
    true=bool(active and active['signal_sign']==sign and counts[source]>0 and 0<=active['tick']/50-cue<=.300+1e-10)
    delay=1000*(active['tick']/50-cue) if true else 300.
    return dict(source=source,count=None if source is None else int(counts[source]),first_label=None if active is None else active['signal_sign'],
          tick=None if active is None else active['tick'],correct_by_horizon=true,capped_ms=delay,host_ms=None if active is None else 1000*(active['applied_host']-witness['host_s']),
          mixed_frame=int(first_any) if first_any!=first_full else None,
          n_at_any=int(counts[first_any]),silence=active is None,any_ms=earliest(first_any),full_ms=earliest(first_full))
def mean(rows,key):return float(np.mean([r[key] for r in rows])) if rows else None
def main():
    assert (SRC/'station-released-utc.txt').is_file(),'holdout is sealed'
    subprocess.run(['sha256sum','--quiet','-c','prediction.sha256'],cwd=R,check=True)
    D=read(SRC/'design.json');assign=D['assignments'];assert len(assign)==80 and all((SRC/'cases'/'-'.join(x)/'finished.txt').is_file() for x in assign)
    pred=read(R/'bound.json');ix={p['phase']:p for p in pred['phase_table']};res=[]
    for spec in sorted(D['clips'],key=lambda x:x['phase_tick']):
        rid=spec['clip_id'];sig=spec['assigned_color'];phase=spec['phase_tick'];cue=spec['cue_s'];j=round(cue*200)//20*3
        p=ix[phase];a=j+p['first_any_frame'];b=j+p['first_full_frame']
        obs=[info(SRC/'cases'/f'{rid}-{sig}-{h}',sig,cue,a,b) for h in ('P0','M0')]
        sham=[info(SRC/'cases'/f'{rid}-none-{h}','never',cue,a,b) for h in ('P0','M0')]
        P,M=obs
        assert P['n_at_any']==M['n_at_any']==p['first_any_new']
        terms=dict(available_gap_on_P=P['full_ms']-P['any_ms'],arrival_difference_any=P['any_ms']-M['any_ms'],
                P_excess_vs_first_full=P['capped_ms']-P['full_ms'],M_excess_vs_first_any=M['capped_ms']-M['any_ms'])
        actual=P['capped_ms']-M['capped_ms'];assert abs(actual-(terms['available_gap_on_P']+terms['arrival_difference_any']+terms['P_excess_vs_first_full']-terms['M_excess_vs_first_any']))<1e-7
        res.append(dict(phase=phase,route=rid,sign=sig,mixed=(a!=b),first_any_frame=a,first_full_frame=b,new_in_any=p['first_any_new'],
                    zero_offset_predicted=p['native_zero_gain_ms'],P=P,M=M,sham_false=[not x['silence'] for x in sham],gain_ms=round(actual,8),decomposition_ms=terms))
    def summary(rows):
        return dict(n=len(rows),earlier=sum(r['gain_ms']>0 for r in rows),same=sum(r['gain_ms']==0 for r in rows),
                    later=sum(r['gain_ms']<0 for r in rows),mean_gain_ms=mean(rows,'gain_ms'),
                    both_correct=sum(r['P']['correct_by_horizon'] and r['M']['correct_by_horizon'] for r in rows),
                    mean_terms={k:float(np.mean([r['decomposition_ms'][k] for r in rows])) for k in res[0]['decomposition_ms']})
    signed=dict(rows=res,all=summary(res),mixed=summary([r for r in res if r['mixed']]),unmixed=summary([r for r in res if not r['mixed']]))
    (R/'observed.json').write_text(json.dumps(signed,indent=2,allow_nan=False)+'\n')
    g=signed['all'];m=signed['mixed'];f=signed['unmixed'];tt=g['mean_terms'];hs=sum(sum(r['sham_false']) for r in res)
    lines=['# Сверка неизменённого предсказания после закрытия 80 проездов','',
      f"Календарь точно восстановил числа фотонных подвыборок у P0/M0 на всех 20 новых событиях. Частичные кадры наблюдались в {m['n']}/20 случаях. Реальное среднее изменение времени до первого верного физического действия, с 300-миллисекундным штрафом по зарегистрированному правилу, составило {g['mean_gain_ms']:+.2f} мс. M0 раньше в {g['earlier']}, одновременно в {g['same']}, позже в {g['later']}. В {g['both_correct']}/20 обе головы дали правильное действие в срок. На 40 контрольных проездах ложных первых ответов {hs}. [Заранее подписанный расчёт](README.md)",'',
      f"На пяти смешанных фазах средний измеренный выигрыш {m['mean_gain_ms']:+.2f} мс, на остальных 15 — {f['mean_gain_ms']:+.2f} мс. Теоретические 8–9 мс относятся к двум идеальным признакам, одинаковой постоянной доставке, видимости и распознаваемости первого полного кадра. В исполненном опыте реальные потоки и вычислительные задержки отдельны у каждого метода.",
      '','| Остаток | Цвет | Первые кадры any / full | Новых в any | Источник P / M | Физический выигрыш M, мс | Информационный зазор на реальном расписании P, мс | Разница доставки any P−M, мс |','|---|---|---:|---:|---|---:|---:|---:|']
    for x in res:
        v=x['decomposition_ms'];lines.append(f"| {x['phase']} | {x['sign']} | {x['first_any_frame']} / {x['first_full_frame']} | {x['new_in_any']} | {x['P']['source']} / {x['M']['source']} | {x['gain_ms']:+.0f} | {v['available_gap_on_P']:+.0f} | {v['arrival_difference_any']:+.0f} |")
    lines+=['',f"После чтения реальных моторных квитанций парный эффект раскладывается в среднем как {tt['available_gap_on_P']:+.2f} мс между первым действительно доставленным полностью/хотя бы частично новым кадром на P, {tt['arrival_difference_any']:+.2f} мс различия двух расписаний для первого частичного либо полного кадра и {tt['P_excess_vs_first_full']:+.2f} мс дополнительного отставания P от полного. Из этой суммы вычитается {tt['M_excess_vs_first_any']:+.2f} мс дополнительного отставания M от первого информативного кадра. Расчёт проверен на каждой паре, в том числе при штрафе за ошибку. Эти слагаемые описывают полученное время. Оптическая видимость и изменение собственной траектории могут влиять на распознавание, поэтому слагаемые не доказывают независимые причинные эффекты. [Все 20 пар и штрафы](observed.json) · [Основной независимый опыт](../north-star-mixed-material-phase-confirm-v1/REGISTRATION.md)"]
    (R/'OBSERVED.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
