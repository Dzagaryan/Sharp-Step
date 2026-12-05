from report import *
def verify():
    e=P/'event';rs=parse(e/'timelines.json');check={}
    for tag in SPEC['holdout']:
        name=DES[tag]
        with np.load(e/'point-traces'/(tag+'.npz')) as file:d=dict(file)
        rows=rs['routes'][name]['groups'];cnt={}
        if not len(d['ids']):check[name]=dict(N=0);continue
        n=d['mask'].sum(1);m=d['mask'];s={}
        for phase in ('fixed','event','late_rgb'):
            for arm in ('prev','current'):
                label=phase+'_'+arm;p=d[label];error=np.minimum(20,np.linalg.norm(p-d['target'],axis=2))
                if phase=='late_rgb':error[~d[label+'_valid']]=20
                s[label]=(error*m).sum(1)/n.clip(1)
            key='rgb' if phase=='late_rgb' else phase
            for group,v in [('all',np.ones(len(n),bool)),('large',d['large_change'])]:
                gain=(s[phase+'_prev'][v]-s[phase+'_current'][v]).mean()
                z=abs(gain-rows[group]['paired'][key]);assert z<.00002
                cnt[group+'_'+key]=z
        check[name]=dict(N=len(n),points=int(m.sum()),max_disagreement_px=max(cnt.values()))
    write(e/'point-verification.json',check)
def update():
    verify();e=P/'event';sd=parse(e/'sensitivity.json');cc=parse(e/'results.json');ln=parse(e/'timelines.json');test=list(SPEC['holdout']);a=cc['event5']['all'];allv=a['contrasts'];s=sd['asymmetric']['all'];sf=sd['SIFT-points']['all'];oo=ln['leave_one_mission_out']['all']
    block=['','### Проверка одинаковых событий и сообщений','',f"Всего {sum(a['N'])} подходящих новых публикаций в трёх поездках. Преимущество численной команды, поданной после законченного прошлого изображения, над непосредственно предыдущим сообщением — **{inter(allv['current vs prev']['gain'])} px480**, или **{si(.4*allv['current vs prev']['gain'][0])} px192**. Подмена численного содержания текущего пакета на предыдущее при той же временной метке даёт {inter(allv['current vs zero']['gain'])} px480. На всех трёх миссиях знак одинаков. При последовательном исключении по одной поездке выигрыш остаётся положительным; диапазон средних по двум оставшимся {si(min(v['event'] for v in oo.values()))}…{si(max(v['event'] for v in oo.values()))} px480. На LMB-1 нет назначений, отвечающих временному условию. ",
    '', '| Отложенная миссия | Окон | Аналогичный фиксированный −50 мс | На новом сообщении, px480 | После RGB, px480 | Эффект на всех оставшихся при исключении строки |','|---|---:|---:|---:|---:|---:|']
    for tag in test:
        name=DES[tag];r=ln['routes'][name]['groups']['all'];p=r['paired'];block.append('| '+' | '.join((name,str(r['N']),si(p['fixed']),si(p['event']),si(p['rgb']),si(oo[name]['event']) if name in oo else '—'))+' |')
    block+=['', 'Все три оценки в каждой строке используют одинаковые идентификаторы снимков и точек, одну замороженную событийную голову и один контраст между последним допустимым операторским payload и непосредственно предыдущим. Слово «последний» относится к времени решения. Пакет LEICA-2 обычно приходит на 0,15 мс после фиксированного cutoff, пакет PIL-2 — раньше него. На графике сохранено настоящее направление времени; +21,5 мс означает теоретическое окончание экспозиции последней строки, а вычисление LK происходит после доступности снимка. Задержка доставки/обработки зарубежной камеры не измерена.', '',
    '![Прибавка численного сообщения на трёх физических шкалах времени](command-event-timeline.png)', '',
    f"При переводе задержки команды на 20 мс с сохранением только 5 мс задержки у IMU обе системы получают ещё 15 мс настоящих измерений после source timestamp пакета. Тогда на тех же {sum(s['N'])} событиях выигрыш {inter(s['diff']['current vs prev'])} px480. На независимой оптической метке SIFT — {inter(sf['diff']['current vs prev'])} px480 до кадра и {inter(sf['diff']['late_rgb_current vs late_rgb_prev'])} после кадра, {sum(sf['points'])} сопоставлений в {sum(sf['N'])} окнах. Это небольшой физический прогностический сигнал в заданном фазовом режиме. Он не достигает зарегистрированной практически значимой величины +0,10 px480. Измерение с вмешательством в реальную команду или результат реального действия отсутствуют. [Проверка различных задержек и SIFT](event/sensitivity.json) · [Удаление каждой миссии](event/timelines.json) · [Повторный расчёт по координатам](event/point-verification.json) · [Оптические следы](event/point-traces)"]
    main=P/'README.md';txt=main.read_text();i=txt.index('## Двенадцать фактических уставок');txt=txt[:i]+'\n'.join(block)+'\n\n'+txt[i:]
    intro='\nДополнительный тест привязал решение к новой публикации между фотографиями. Знание численного содержания доставляемого пакета даёт '+inter(allv['current vs prev']['gain'])+' px480 на трёх подходящих миссиях и '+inter(allv['late_rgb_current vs late_rgb_prev']['gain'])+' после поступления следующего RGB. Это согласуется с небольшим преимуществом доступа к команде до кадра при наблюдаемом режиме. Реальное ROS-время доставки отсутствует, проверка событий выполнена после основного наблюдения и порог практической пользы не пройден. [Сравнение четырёх назначенных миссий](event/results.json) · [График по трём доступным миссиям](command-event-timeline.png)\n'
    idx=txt.index('\n## Что камера');txt=txt[:idx]+intro+txt[idx:];main.write_text(txt.replace('зарубежной камеры','физической камеры'))
if __name__=='__main__':update()
