from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
from math import sqrt, isclose
from zipfile import ZipFile
from io import TextIOWrapper
import csv, json
import cairo, gi
gi.require_version('Pango', '1.0')
gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango, PangoCairo

out = Path(__file__).parent
sets = {}
with ZipFile(out/'paired.zip') as archive:
    for label, src, phase, metricmap, arms, expected in (
        ('early','grid','pre',('deg','mm','ordered'),('sensor','plan'),108),
        ('close','grid','close',('deg','mm','ordered'),('sensor','plan'),108),
        ('deep','deep','',('deg','mm'),('sensors','commands'),927),
    ):
        ref = json.loads(archive.read(src+'.json'))
        with archive.open(src+'-frames.csv') as f:
            frames = list(csv.DictReader(TextIOWrapper(f, encoding='utf-8')))
        group = [r for r in frames if r.get('phase', '') == phase]
        results = []
        for metric in metricmap:
            pairs = defaultdict(dict)
            for r in group:
                key = (r['fam'], r.get('clip',r.get('route')), int(r['frame']))
                arm = r.get('model',r.get('k'))
                assert arm not in pairs[key]
                pairs[key][arm] = float(r[metric])
            assert len(pairs) == expected
            fam = defaultdict(lambda: [[], []])
            for (family, _, _), armscores in pairs.items():
                assert set(armscores) == set(arms)
                for col, arm in enumerate(arms):
                    fam[family][col].append(armscores[arm])
            assert len(fam) == 18
            rmse = [[sqrt(mean(col)) for col in family] for family in fam.values()]
            base, extra = map(mean, zip(*rmse))
            gain = base - extra
            half = 2.1098155778*stdev(a-b for a,b in rmse)/sqrt(len(rmse))
            old = ref[(phase+'-' if phase else '')+metric]
            assert all(isclose(v,w,rel_tol=0,abs_tol=1e-6) for v,w in zip(
                (base,extra,gain-half,gain+half),(old['sensor'],old['plan'],*old['gain'][1:])))
            results.append((metric,base,extra,gain/base*100,gain-half,gain+half))
        sets[label] = results
def ru(v,d,sign=False):
    return format(v,('+' if sign else '')+'.'+str(d)+'f').replace('.',',').replace('-','−')

width,height=595,842
surf=cairo.PDFSurface(str(out/'table.pdf'),width,height)
surf.set_metadata(cairo.PDF_METADATA_TITLE,'SharpStep Go2 · Влияние команд на прогноз траектории камеры')
ctx=cairo.Context(surf)
ink='#172F39'; accent='#086852'; quiet='#48616B'; rule='#C2D3D3'; pale='#EFF6F3'; white='#FFFFFF'
left=38; total=519
def col(h):
    ctx.set_source_rgb(*[int(h[i:i+2],16)/255 for i in [1,3,5]])
def rect(x,y,w,h,tint):
    col(tint); ctx.rectangle(x,y,w,h); ctx.fill()
def put(s,x,y,w,fs=10,tint=ink,bold=False):
    layout=PangoCairo.create_layout(ctx)
    d=Pango.FontDescription(); d.set_family('Noto Sans');d.set_absolute_size(round(1024*fs))
    d.set_weight(Pango.Weight.SEMIBOLD if bold else Pango.Weight.NORMAL)
    layout.set_font_description(d);layout.set_width(w*1024);layout.set_text(s,-1)
    layout.set_spacing(round(fs*.14*1024))
    col(tint);ctx.move_to(x,y);PangoCairo.show_layout(ctx,layout)
    return layout.get_size()[1]/1024
def para(s,y,fs=10,tint=ink,bold=False):
    return y+put(s,left,y,total,fs,tint,bold)
put('SharpStep   /   Unitree Go2',left,24,280,10,accent,True)
put('Симуляция   ·   6 декабря 2026',365,24,192,9,quiet)
rect(left,45,total,.65,rule)
y=para('Насколько команды улучшают прогноз траектории камеры?',59,22,ink,True)+10
y=para('На 108 кадрах сравнили два прогноза для одних и тех же поворотов. Оба используют IMU, датчики суставов и контакта стоп. Второй дополнительно получает заранее переданную команду продолжить, остановить или развернуть поворот.',y,10.6)+15
def table(y, sections):
    widths=[141,72,86,74,146]
    assert sum(widths)==total
    xs=[left+sum(widths[:i]) for i in range(len(widths))]
    def row(y, values, h, bg, tint=ink, bold=False, fs=9.6):
        rect(left,y,total,h,bg)
        for x,w,v in zip(xs,widths,values):
            size=put(v,x+6,y+4,w-10,fs,tint,bold)
            assert size+5<=h,(v,size,h)
        return y+h
    y=row(y,['Ошибка (RMSE)','Только\nдатчики','Датчики\n+ команды','Снижение\nошибки, %','95% ДИ разности\nв единицах метрики'],34,accent,white,True,9.3)
    for name,key in sections:
        rect(left,y,total,21,pale)
        put(name,left+6,y+3,total-12,9.6,accent,True); y+=21
        for metric,a,b,g,lo,hi in sets[key]:
            title={'deg':'Вращение, °','mm':'Перемещение, мм','ordered':'Проекция точек, пикс.'}[metric]
            digits=4 if metric=='deg' and key!='early' else 3
            digits_ci=(5 if key=='deep' else 4) if metric=='deg' else 3
            y=row(y,[title,ru(a,digits),ru(b,digits),ru(g,1,True),ru(lo,digits_ci,True)+'  …  '+ru(hi,digits_ci,True)],21,white)
            rect(left,y-.4,total,.4,rule)
    return y
y=table(y,[('Прогноз до съёмки  ·  последние данные за 20–25 мс до центра кадра','early'),('Оценка к концу считывания  ·  последние данные через 10 мс после центра кадра','close')])+11
y=para('В раннем прогнозе команда снизила ошибку вращения на 18,3%. Для перемещения разница составила 0,004 мм, и доверительный интервал включает ноль. К концу считывания выигрыш по обеим компонентам также не подтвердился.',y,10.6,ink,True)+13
y=para('Проверка на предикторе DeepBlind',y,13.7,ink,True)+4
y=para('Отдельная выборка из 927 кадров с сильным движением. Сравнили одну модель с выключенными и включёнными входами команд корпуса, целей суставов и плана поворота.',y,10)+7
y=table(y,[('Данные доступны к концу считывания','deep')])+12
y=para('Как рассчитан выигрыш',y,12,ink,True)+3
y=para('Истина — записанные позы симулятора. Вращение и перемещение измерены в пяти точках 20-мс траектории относительно её середины. Ошибка проекции измерена на 63 точках на глубине 1 м при ширине изображения 192 пикселя.',y,9.7)+5
y=para('RMSE усреднена по 18 независимым семействам в каждой серии. Снижение ошибки равно 100 × (1 − RMSE с командами / RMSE по датчикам). 95% ДИ — парный интервал Стьюдента для разности ошибок «только датчики» минус «датчики + команды».',y,9.7)+8
assert y<791,y
rect(left,796,total,.6,rule)
put('Данные проекта    forecast-confirm  (108 кадров)    ·    go2-deepblind-command-20261205 / fresh  (927 кадров)',left,803,total,8,quiet)
ctx.show_page();surf.finish()
print('Макет, нижняя граница текста',y)
