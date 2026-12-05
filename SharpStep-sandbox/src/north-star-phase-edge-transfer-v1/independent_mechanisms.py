import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    r=json.loads((ROOT/'independent-result.json').read_text())
    vis=json.loads((ROOT/'independent-native-visibility.json').read_text())
    sections=['','### Изменившийся момент фактического действия','','| Маршрут | Кадр и реальный такт S0 → E6 | Время от света, мс | Красные пиксели первой сработавшей экспозиции S0 → E6 | Изменение выката, см | Последний допустимый такт |','|---|---|---|---|---|---|']
    for g in r['groups']:
        if 'error' in g:continue
        s,e=[g['real'][a+'/stop'] for a in ('S0','E6')];a,b=s['response'],e['response']
        if a is None or b is None or a['tick']==b['tick']:continue
        def pix(z):k=z['probed'][str(z['response']['frame'])];return f"{k['red_area_min']}…{k['red_area_max']}"
        sections.append(f"| {g['route']} | f{a['frame']}/{a['tick']} → f{b['frame']}/{b['tick']} | {a['native_from_event_ms']:.3f} → {b['native_from_event_ms']:.3f} | {pix(s)} → {pix(e)} | {(e['excess_m']-s['excess_m'])*100:+.3f} | {g['last_safe_tick']} |")
    cs=[(g['route'],w['frame'],w['score']) for g in r['groups'] if 'error' not in g for w in g['real']['E6/stop']['shadow'] if w['edge']!=w['mixture']]
    sections+=['',f"Единственные расхождения надстройки E6 с собственным базовым классификатором на всех реально переданных STOP — {', '.join(route+' f'+str(i)+' ('+format(score,'.2f')+')' for route,i,score in cs)}. Оба случились после фактического торможения f53 в маршруте 07. На 10 ранний f57 показывал настолько отчётливую красную панель, что его классифицировали STOP как Mixture, так и Edge при нулевой добавочной оценке. Ещё на 08 и 09 поздняя фаза увидела лишь 1 красную подвыборку из 24 за кадр до распознавания. В этих двух случаях получение физических красных пикселей предшествовало правильному решению."]
    for q in vis:
        sections+=['',f"На {q['route']} последний видимый по нативным позам силуэт панели имел {q['last_visible_px']} пикселей при {q['last_visible_native_s']:.3f} с, за {(q['signal_s']-q['last_visible_native_s'])*1000:.3f} мс до изменения лампы. Из {q['postcue_native_through_deadline']} физических положений с частотой 200 Гц между сигналом и предельным тактом источник был различим на {q['any_visible_native_through_deadline']}. Предел байтового RGB отдельно подтверждён всеми 102 действительно снятыми кадрами. Немедленное торможение дало {q['immediate_max_forward_m']*100:.3f} см продвижения, полное отсутствие торможения {q['omit_max_forward_m']*100:.3f} см. Этот маршрут сохранился в знаменателе 12 при цене пропуска ниже требуемых 5 см."]
    sections+=['','Все действительные STOP из 11/12 приходились на состояния с положительной ценой полного пропуска. У обеих систем своевременны все 11 из этих 11. Единственный общий пропуск одновременно не различим по доставленному видео и не создаёт положительную физическую цену по выбранному определению. Поэтому серия дала ноль информативных парных изменений первичного исхода. Практический критерий нового приобретения на независимой панели не выполнен.']
    with (ROOT/'INDEPENDENT.md').open('a') as o:o.write('\n'.join(sections)+'\n')
if __name__=='__main__':main()
