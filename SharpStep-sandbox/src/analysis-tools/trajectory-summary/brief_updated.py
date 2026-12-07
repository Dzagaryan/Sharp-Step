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
    label(section,L,62,UW,10.8,'bold',teal)
    y=87+label(title,L,85,UW,23.5,'bold')+12
    box(L,803,UW,.7,rule)
    label('SharpStep   ·   Симуляция Go2' if num==4 else 'SharpStep   ·   Симуляция Go2   ·   12 независимых тестовых стартов',L,811,465,8.5,cl=dim)
    label(str(num)+' / 4',505,810,51,9.1,'bold',teal,align='right')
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
def table(headers,rows,widths,align=None,fs=10,pad=7,markers=None,compact=False):
    global y
    assert sum(widths)==UW,(sum(widths),UW)
    if align is None:align=['left']+['right']*(len(widths)-1)
    for i,rec in enumerate([headers,*rows]):
        assert len(rec)==len(widths)
        ishead=(i==0);size=9.0 if ishead else fs
        h=max(label(t,0,0,w-2*pad,size,'medium' if ishead else 'normal',paint=False) for w,t in zip(widths,rec))+(5 if compact else 11)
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
meas=json.loads((D/'clock.json').read_text())
grid={(r['exp'],r['imu'],r['cmd']):r for r in meas['cells']}
C=(5,20,50);rows=[(e,t) for e in (10,20,30,40) for t in (5,40)]
def sim(r):return '['+f(r['simlo'])+' … '+f(r['simhi'])+']'
def delta(e,t,c):return grid[e,t,c]['gain']['mean']
def hz(p):return str(1000//p)
def confirmed(r):return r['simlo']>0 or r['simhi']<0
page(1,'Прогноз траектории   /   Частота IMU, частота команд и экспозиция','При каких частотах команды улучшают прогноз траектории камеры?')
callout('При экспозиции 20 мс и редкой IMU (25 Гц) добавление команд снизило ошибку plan-film при всех трёх частотах их опроса. При быстрой IMU (200 Гц) на той же экспозиции выигрыш не подтверждён.')
para('Один предиктор plan-film с фиксированными весами. Для каждого из 808 кадров к закрытию поданы все доступные показания датчиков и предыдущие изображения. Парный запуск получает те же входы плюс доступные команды. Метрика — RMSE проекции траектории в пикселях при ширине кадра 192 пикс. Частоты команд в заголовках — частоты опроса предиктором.',10.25,5)
subtitle('Ошибка траектории без команд и с командами, пикс.')
table(['Экспозиция','IMU','Только\nдатчики','+ команды\n200 Гц','+ команды\n50 Гц','+ команды\n20 Гц'],[[str(e)+' мс',hz(t)+' Гц',f(grid[e,t,20]['sensors']),*[f(grid[e,t,c]['commands']) for c in C]] for e,t in rows],[88,62,85,94,94,94],fs=9.6,pad=6,compact=True)
subtitle('На сколько команды снизили ошибку в тех же запусках, пикс.')
table(['Экспозиция','IMU','Окон с 0\nзамеров IMU¹','Команды\n200 Гц','Команды\n50 Гц','Команды\n20 Гц'],[[str(e)+' мс',hz(t)+' Гц',f(grid[e,t,20]['imu0']*100,1)+'%',*[si(delta(e,t,c))+(' *' if confirmed(grid[e,t,c]['gain']) else '') for c in C]] for e,t in rows],[88,62,85,94,94,94],fs=9.6,pad=6,compact=True)
para('Выигрыш = ошибка без команд минус ошибка с командами. Плюс означает улучшение. Звёздочка означает, что одновременный 95% интервал по 24 ячейкам исключает ноль. ¹ Только замеры IMU, сделанные внутри окна и доставленные к его закрытию. IMU 25 Гц даёт замер каждые 40 мс, IMU 200 Гц — каждые 5 мс.',9.4,0,dim)
end(1)
page(2,'Парные сравнения   /   plan-film','Как меняется выигрыш команд при изменении одного параметра?')
para('В каждой строке меняется один параметр. На тех же кадрах сравниваем выигрыш команд до и после изменения. В последнем столбце — разность этих выигрышей в пикселях.',10.5,8)
kset=[('IMU\n200 → 25 Гц','Окно 20 мс\nКоманды 50 Гц',(20,5,20),(20,40,20),'imu_20_20'),('Опрос команд\n200 → 20 Гц','Окно 20 мс\nIMU 200 Гц',(20,5,5),(20,5,50),'cmd5to50_20_5'),('Опрос команд\n200 → 20 Гц','Окно 20 мс\nIMU 25 Гц',(20,40,5),(20,40,50),'cmd5to50_20_40'),('Экспозиция\n10 → 40 мс','IMU 200 Гц\nКоманды 50 Гц',(10,5,20),(40,5,20),'exp_5_20'),('Экспозиция\n10 → 40 мс','IMU 25 Гц\nКоманды 50 Гц',(10,40,20),(40,40,20),'exp_40_20')]
stats=meas['contrasts'];cs=[stats[k] for x,y,a,b,k in kset]
table(['Что меняем','Что фиксируем','Выигрыш\nдо → после','Разность выигрышей\nи 95% интервал, пикс.'],[[x,y,si(delta(*a))+' → '+si(delta(*b)),si(stats[k]['mean'])+'  '+sim(stats[k])] for x,y,a,b,k in kset],[103,102,127,185],fs=9.4,pad=5,markers=['up' if r['simlo']>0 else 'down' if r['simhi']<0 else '' for r in cs])
para('Самый ясный эффект дала частота IMU. За окно 20 мс при IMU 25 Гц своевременный замер отсутствовал в '+f(100*grid[20,40,20]['imu0'],1)+'% случаев. При IMU 200 Гц такой пропуск отсутствовал. При редкой IMU команды давали выигрыш даже при опросе всего 20 Гц.',10.5)
para('Влияние частоты самих команд оказалось меньше. При быстрой IMU более редкий опрос (20 Гц вместо 200 Гц) увеличил выигрыш на '+f(stats['cmd5to50_20_5']['mean'])+' пикс. При редкой IMU интервал этой разности включает ноль. Опрос меняет доступность команд предиктору. Моторные действия во всех опытах физически исполнялись каждые 20 мс.',10.4)
subtitle('Если за экспозицию от датчиков не пришло ничего')
bb=[(name,db['bins'][name+'_no_sensor_delivery']) for name in ('plan-film','inertial-lstm','lag-response')]
table(['Предиктор','Без команд','С командами','Выигрыш [95% ДИ], пикс.'],[[name,f(r['sensors']),f(r['commands']),diff(r)] for name,r in bb],[119,87,87,224],fs=9.8,pad=6,markers=[marker(r) for name,r in bb])
para('Эта таблица объединяет 504 режима, включая совместное разрежение IMU, суставов и контактов. Отбирались окна без поступивших пакетов всех трёх потоков. Здесь указаны обычные парные 95% интервалы.',9.5,7,dim)
para('Для сетки частот зафиксированы фаза опроса 0 мс, период суставов 20 мс и контактов 10 мс. Совпадают центры всех 808 кадров. Расчёт по сохранённым прогонам, 12 равновзвешенных стартов. Для разностей выигрышей интервалы одновременные по 37 сопоставлениям, 9 999 парных бутстреп-выборок.',9.2,0,dim)
end(2)
page(3,'Время прогноза','Как меняется прогноз, если датчики доступны только до экспозиции?')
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
end(3)
import csv
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg
page(4,'Геометрия кадра   /   Unitree Go2','Какую долю ошибки rolling shutter устраняет каждая траектория?')
data={}
with (D/'rs.csv').open() as src:
    for row in csv.DictReader(src):
        if row['group']=='all':
            data[row['name'],row['depth'],row['path']]={k:float(row[k]) for k in ('raw','error','pct','pctlo','pcthi')}
def obs(method,depth,trajectory):return data[method,depth,trajectory]
sel=db['top'];paths=['true','best','worst'];shown=[]
raw=obs('differential','stereo','true')['raw']
samples=[obs('differential','stereo',k) for k in paths]
callout('Корректор differential со стереоглубиной устранил '+f(samples[0]['pct'],1)+'% искажения с истинной траекторией, '+f(samples[1]['pct'],1)+'% с лучшим прогнозом и '+f(samples[2]['pct'],1)+'% с худшим.')
para('808 кадров симуляции Go2, считывание 20 мс, без деблюра. Исходная ошибка без коррекции — '+f(raw)+' пикс. Устранённая доля = 100% × (1 − остаточная ошибка / исходная ошибка). Внутри строки меняется только траектория.',10.2,5)
subtitle('В ячейках — устранённая доля (%) и остаточная ошибка (пикс.)')
for dep,lab in [('stereo','Стерео'),('truth','Истинная')]:
    for m in sel:
        vs=[obs(m,dep,k) for k in paths]
        for k,r in zip(paths,vs):
            assert abs(100*(1-r['error']/raw)-r['pct'])<1e-8
            shown.append(dict(depth=dep,method=m,trajectory=k,**r))
        shown_text=[f(r['pct'],2)+'% / '+f(r['error']) for r in vs]
        # The table reader compares different trajectory inputs within each row.
        if len(shown)==3:rows_rs=[]
        rows_rs.append([lab,m,*shown_text])
table(['Глубина','Корректор','Истинная\nтраектория','Лучший прогноз\nlag-response','Худший прогноз\ncontact-kernel'],rows_rs,[64,88,113,125,127],fs=9.6,pad=5)
oracle=db['oracle']['differential_stereo_best']
para('Оба прогноза сделаны за 8 мс до открытия с командами. У differential со стереоглубиной замена худшего прогноза лучшим добавила '+f(samples[1]['pct']-samples[2]['pct'],1)+' п. п. устранённой ошибки, а замена лучшего истинной траекторией — ещё '+f(samples[0]['pct']-samples[1]['pct'],1)+' п. п. ('+f(oracle['gain'])+' пикс., 95% ДИ '+f(oracle['lo'])+'–'+f(oracle['hi'])+'). Тот же порядок получен у всех десяти корректоров.',10.0,7)
# Use the original published PDF artwork, clipped in its own PDF coordinates.
subtitle('График из отчёта 6 декабря · архивный опыт на 108 кадрах')
x0,y0,x1,y1=43,170,521,327
scale=1.025
handle=Rsvg.Handle.new_from_file(str(D/'old-page.svg'))
rect=Rsvg.Rectangle();rect.x=0;rect.y=0;rect.width=595;rect.height=842
c.save();c.translate(L,y);c.scale(scale,scale);c.rectangle(0,0,x1-x0,y1-y0);c.clip();c.translate(-x0,-y0)
assert handle.render_document(c,rect)
c.restore();y+=(y1-y0)*scale+4
para('На графике — 18 стартов, известная плоскость на глубине 1 м и изображение шириной 192 пикс. Чем короче полоса, тем меньше остаток. В этом опыте ранний прогноз по датчикам устранил 52,4% исходной ошибки, а добавление плана повысило долю до 65,7%.',9.4,0,dim)
end(4);surface.finish()
with (D/'rolling-shutter-percentages.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=shown[0]);writer.writeheader();writer.writerows(shown)
