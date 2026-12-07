from pathlib import Path
import json,cairo,gi
gi.require_version('Pango','1.0');gi.require_version('PangoCairo','1.0')
from gi.repository import Pango,PangoCairo
D=Path(__file__).parent
db=json.loads((D/'numbers.json').read_text())
W,H=595.28,841.89;L=39;UW=517
surface=cairo.PDFSurface(str(D/'brief.pdf'),W,H);c=cairo.Context(surface)
surface.set_metadata(cairo.PDF_METADATA_TITLE,'SharpStep Go2. Команды, прогноз траектории и коррекция rolling shutter')
surface.set_metadata(cairo.PDF_METADATA_SUBJECT,'Краткий отчёт по трём экспериментальным вопросам')
ink='#142c38';dim='#435d68';teal='#006c64';light='#e8f4f0';headbg='#204451';rule='#bbcdcf';white='#ffffff';alt='#f3f6f7';bad='#8b441f'
def col(h):c.set_source_rgb(*[int(h[i:i+2],16)/255 for i in [1,3,5]])
def box(x,y,w,h,cl):col(cl);c.rectangle(x,y,w,h);c.fill()
def label(s,x,y,w,fs,weight='normal',cl=ink,align='left',paint=True):
    ly=PangoCairo.create_layout(c);fd=Pango.FontDescription();fd.set_family('Noto Sans');fd.set_absolute_size(round(1024*fs))
    fd.set_weight({'normal':Pango.Weight.NORMAL,'medium':Pango.Weight.MEDIUM,'bold':Pango.Weight.BOLD}[weight])
    ly.set_font_description(fd);ly.set_width(round(w*1024));ly.set_text(str(s),-1);ly.set_wrap(Pango.WrapMode.WORD_CHAR);ly.set_spacing(round(.9*1024))
    ly.set_alignment({'left':Pango.Alignment.LEFT,'right':Pango.Alignment.RIGHT,'center':Pango.Alignment.CENTER}[align])
    if paint:
        col(cl);c.move_to(x,y);PangoCairo.show_layout(c,ly)
    return ly.get_size()[1]/1024
def f(x,n=4):return f'{float(x):.{n}f}'.replace('-','−').replace('.',',')
def si(x,n=4):return ('+' if float(x)>0 else '')+f(x,n)
def ci(r,n=4,sign=False):
    items=(r.get('low',r.get('lo')),r.get('high',r.get('hi')))
    fmt=si if sign else f
    return '['+fmt(items[0],n)+' … '+fmt(items[1],n)+']'
def diff(r,n=4):return si(r['gain'],n)+'  '+ci(r,n)
y=0
def page(num,section,title):
    global y
    surface.set_page_label(str(num));surface.add_outline(cairo.PDF_OUTLINE_ROOT,title,'page='+str(num),cairo.PDFOutlineFlags.OPEN)
    box(L,29,25,3,teal)
    label('SHARPSTEP   /   UNITREE GO2',L+33,23,260,9.3,'bold',teal)
    label('Краткий отчёт   ·   7 декабря 2026',325,23,231,9.2,cl=dim,align='right')
    box(L,46,UW,.7,rule)
    label('Вопрос '+str(num)+' из 3     /     '+section,L,62,UW,10.8,'bold',teal)
    y=87+label(title,L,85,UW,23.5,'bold')+12
    box(L,803,UW,.7,rule)
    label('SharpStep   ·   Симуляция Go2   ·   12 независимых тестовых стартов',L,811,465,8.5,cl=dim)
    label(str(num)+' / 3',505,810,51,9.1,'bold',teal,align='right')
def para(st,fs=10.4,after=10,cl=ink,wt='normal'):
    global y
    y+=label(st,L,y,UW,fs,wt,cl)+after
def subtitle(st):
    global y
    y+=4;y+=label(st,L,y,UW,12,'bold')+6
def callout(st):
    global y
    h=label(st,0,0,UW-25,11,'medium',paint=False)+20
    box(L,y,UW,h,light);box(L,y,2.7,h,teal);label(st,L+12,y+9,UW-25,11,'medium');y+=h+13
def table(headers,rows,widths,align=None,fs=10,pad=7,markers=None):
    global y
    assert sum(widths)==UW,(sum(widths),UW)
    if align is None:align=['left']+['right']*(len(widths)-1)
    for i,rec in enumerate([headers,*rows]):
        assert len(rec)==len(widths)
        ishead=(i==0);size=9.0 if ishead else fs
        h=max(label(t,0,0,w-2*pad,size,'medium' if ishead else 'normal',paint=False) for w,t in zip(widths,rec))+11
        box(L,y,UW,h,headbg if ishead else white if i%2 else alt)
        x=L
        for k,(w,t) in enumerate(zip(widths,rec)):
            tone=white if ishead else ink
            weight='medium' if ishead or k==0 else 'normal'
            if not ishead and markers is not None and k==len(rec)-1:
                if markers[i-1]=='up':tone=teal;weight='bold'
                if markers[i-1]=='down':tone=bad;weight='bold'
            ht=label(t,0,0,w-2*pad,size,weight,paint=False)
            label(t,x+pad,y+(h-ht)/2-.5,w-2*pad,size,weight,tone,align[k])
            x+=w
        if not ishead:box(L,y+h-.45,UW,.45,rule)
        y+=h
    y+=9
def end(i):
    print(i,round(y,1));assert y<796,(i,y)
    c.show_page()
def E(h,m='projection_px'):return db['e'][str(h)+'_'+m]
def marker(r):
    if r.get('low',r.get('lo'))>0:return 'up'
    if r.get('high',r.get('hi'))<0:return 'down'
    return ''
page(1,'Время прогноза','Как меняется прогноз, если датчики доступны только до экспозиции?')
callout('Чем раньше заканчиваются измерения, тем больше ошибка прогноза. У лучшего предиктора команды частично компенсируют эту потерю за 20, 8 и 4 мс до открытия.')
para('Алгоритм lag-response показал наименьшую ошибку на валидации. Сравниваем две оценки одного и того же движения камеры в течение 20 мс. Веса модели, показания датчиков и предыдущие изображения одинаковы. Во втором прогнозе доступны также полученные к отсечке команды корпуса, суставов и план манёвра.')
subtitle('Ошибка проекции траектории, пиксели')
hs=[1000,20,8,4,1,-1];ers=[E(h) for h in hs]
table(['До какого момента\nдоступны данные','Только\nдатчики','Датчики\n+ команды','Выигрыш команд\nи 95% ДИ, пикс.'],[[('За 1 с до открытия' if h==1000 else 'К закрытию' if h==-1 else 'За '+str(h)+' мс до открытия'),f(r['sensors']),f(r['commands']),diff(r)] for h,r in zip(hs,ers)],[151,77,83,206],markers=[marker(r) for r in ers])
r=db['cutoff'];para('При переходе с отсечки 1 мс на 20 мс до открытия ошибка по одним датчикам выросла на '+f(r['gain'])+' пикс. '+ci(r)+'. Добавление команд за 20 мс снизило ошибку на '+f(E(20)['percent'],1)+'%. К закрытию датчики уже измерили часть движения, и команды ухудшили результат по проекции.',10.25)
subtitle('Из чего складывается эффект за 8 мс до открытия')
ms=[E(8,'rotation_deg'),E(8,'translation_mm')]
table(['Метрика','Только\nдатчики','Датчики\n+ команды','Выигрыш команд\nи 95% ДИ'],[[lab,f(r['sensors']),f(r['commands']),diff(r)] for lab,r in zip(['Вращение, °','Перемещение, мм'],ms)],[151,77,83,206],markers=[marker(r) for r in ms])
para('5 188 кадров, 48 маршрутов. Ошибка проекции — среднеквадратичное расстояние между положениями одних и тех же 3D-точек на изображении 192 × 108 по прогнозу и истинной позе. Меньшее значение лучше. Выигрыш = ошибка без команд минус ошибка с командами. 95% доверительные интервалы (ДИ) рассчитаны с сохранением пар по 12 независимым стартам.',9.2,0,dim)
end(1)
page(2,'Частоты датчиков и команд','Когда редкие измерения усиливают пользу команд?')
callout('При экспозиции 20 мс модель plan-film получила больший выигрыш от команд с IMU 25 Гц, чем с IMU 200 Гц. При полном отсутствии новых показаний польза команд зависела от модели.')
para('Оценка к закрытию на 808 кадрах. Для каждой строки сравниваем одни и те же кадры с командами и без них. В первой таблице период опроса суставов — 20 мс, контактов стоп — 10 мс. Результаты усреднены по двум фазам опроса.')
subtitle('plan-film · экспозиция 20 мс · ошибка проекции, пиксели')
rr=db['clocks']
table(['Период IMU\n(частота)','Опрос\nкоманд','Только\nдатчики','Датчики\n+ команды','Выигрыш команд\nи 95% ДИ, пикс.'],[[str(r['imu'])+' мс ('+str(1000//r['imu'])+' Гц)',str(r['cmd'])+' мс',f(r['sensors']),f(r['commands']),diff(r)] for r in rr],[104,67,65,84,197],markers=[marker(r) for r in rr])
r=db['slowing'];para('При опросе команд каждые 20 мс переход с IMU 5 мс на 40 мс увеличил выигрыш команд на '+f(r['gain'])+' пикс. '+ci(r)+'. В режиме IMU 50 мс выигрыш сохранялся при опросе команд и каждые 20 мс, и каждые 50 мс. Единой лучшей частоты команд для трёх моделей не установлено.',10.25)
subtitle('Фактически доставленные замеры · выигрыш команд, пиксели')
para('Сводка по 504 режимам и экспозициям 10–40 мс. Столбцы «0», «1» и «≥2» считают замеры IMU, сделанные внутри окна и доставленные к закрытию. В последнем столбце за всё окно не получен ни один пакет от IMU, суставов или стоп, включая запоздавшие.',9.8,6)
ns=['lag-response','inertial-lstm','plan-film'];ks=['imu0','imu1','imu2+','no_sensor_delivery']
bb=[[db['bins'][n+'_'+k] for k in ks] for n in ns]
table(['Предиктор','0 IMU','1 IMU','≥2 IMU','Без новых показаний\nвсех датчиков [95% ДИ]'],[[n,*[si(r['gain']) for r in rs[:3]],diff(rs[3])] for n,rs in zip(ns,bb)],[112,61,62,69,213],markers=[marker(rs[3]) for rs in bb])
r=bb[-1][-1];para('Без новых показаний plan-film снизил ошибку на '+f(r['pct'],1)+'%, inertial-lstm тоже получил выигрыш. Для lag-response 95% ДИ включает ноль. При экспозиции 20 мс и периоде IMU 50 мс ни одного своевременного замера IMU не было в '+f(100*rr[2]['zero'],1)+'% окон. При смене частоты опроса команд движение робота оставалось одинаковым.',10.15,0)
end(2)
page(3,'Геометрия кадра','Насколько точность траектории влияет на коррекцию rolling shutter?')
callout('У всех десяти корректоров средняя остаточная ошибка уменьшалась в одном порядке: худший прогноз, лучший прогноз, истинная траектория. Порядок сохранился при обоих источниках глубины.'.replace('в одном порядке: худший прогноз, лучший прогноз, истинная траектория','при переходе от худшего прогноза к лучшему и затем к истинной траектории'))
para('808 одинаковых кадров. Построчное считывание длится 20 мс, выдержка строки мгновенная. Внутри каждой тройки меняется только траектория. Меньшее расстояние между исправленной и истинной проекцией одной и той же видимой точки означает лучшую коррекцию. Деблюр не применялся.')
algs=db['top'];paths=['worst','best','true'];types=['contact-kernel · худший','lag-response · лучший','Истинная траектория']
def rs(n,dep,k):return db['rs'][n+'_'+dep+'_'+k]
raw=rs(algs[0],'stereo','best')['raw']
subtitle('Стереоглубина · остаточная ошибка каждого корректора, пиксели')
table(['Траектория на входе','differential','se3-bspline','local-accel'],[[t,*[f(rs(a,'stereo',k)['error']) for a in algs]] for t,k in zip(types,paths)],[190,109,109,109],fs=10.4)
subtitle('Истинная глубина · та же выборка и те же корректоры')
table(['Траектория на входе','differential','se3-bspline','local-accel'],[[t,*[f(rs(a,'truth',k)['error']) for a in algs]] for t,k in zip(types,paths)],[190,109,109,109],fs=10.4)
iq=db['iq'];para('До коррекции ошибка составляла '+f(raw)+' пикс. Ошибка самой входной траектории на этих кадрах — '+f(iq['contact-kernel'])+' пикс. у contact-kernel и '+f(iq['lag-response'])+' пикс. у lag-response. Оба прогноза сделаны за 8 мс до открытия с командами. Три показанных корректора выбраны на валидации.',10.1)
o=db['oracle']['differential_stereo_best'];q=db['oracle']['differential_truth_best'];s=rs('differential','stereo','best');t=rs('differential','stereo','true')
subtitle('Что даёт замена лучшего прогноза истинной траекторией')
para('У differential эта замена дополнительно устранила '+f(o['gain'])+' пикс. '+ci(o)+' при стереоглубине и '+f(q['gain'])+' пикс. '+ci(q)+' при истинной глубине. Со стереоглубиной доля устранённого исходного искажения выросла с '+f(s['pct'],1)+'% до '+f(t['pct'],1)+'%.',10.6)
para('Все три вывода относятся к симуляции Go2, статичной сцене и разрешению 192 × 108. По физической камере и движущимся объектам эти эксперименты оценки не дают.',9.3,0,dim)
end(3);surface.finish()
