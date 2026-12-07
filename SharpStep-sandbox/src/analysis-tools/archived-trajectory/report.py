from pathlib import Path
import cairo,gi,json,html
gi.require_version('Pango','1.0');gi.require_version('PangoCairo','1.0')
from gi.repository import Pango,PangoCairo
D=Path(__file__).parent
grid=json.loads((D/'grid.json').read_text());deep=json.loads((D/'deep.json').read_text());rgb=json.loads((D/'rgb.json').read_text())['means']
def f(x,n=3):return f'{x:.{n}f}'.replace('-','−').replace('.',',')
W,H=595,842;L=44;R=W-L;ww=R-L
s=cairo.PDFSurface(str(D/'report.pdf'),W,H);c=cairo.Context(s)
s.set_metadata(cairo.PDF_METADATA_TITLE,'SharpStep Go2 — Команды, траектория камеры и остаточная ошибка rolling shutter')
s.set_metadata(cairo.PDF_METADATA_SUBJECT,'Парные сравнения геометрии и RGB на записях симуляции Go2')
ink='#193542';teal='#096552';mut='#47616c';line='#bdd0d1';pale='#edf4f3';white='#ffffff';blue='#497994';orange='#ad582e'
def color(hex):c.set_source_rgb(*[int(hex[i:i+2],16)/255 for i in [1,3,5]])
def box(x,y,w,h,hex):color(hex);c.rectangle(x,y,w,h);c.fill()
def txt(st,x,y,w,size=11,co=ink,bold=False,draw=True):
 ly=PangoCairo.create_layout(c);d=Pango.FontDescription();d.set_family('Noto Sans');d.set_absolute_size(round(1024*size));d.set_weight(Pango.Weight.SEMIBOLD if bold else Pango.Weight.NORMAL)
 ly.set_font_description(d);ly.set_text(st,-1);ly.set_width(round(1024*w));ly.set_spacing(round(1024*size*.14));ly.set_wrap(Pango.WrapMode.WORD_CHAR)
 if draw:color(co);c.move_to(x,y);PangoCairo.show_layout(c,ly)
 return ly.get_size()[1]/1024
def wrap(st,y,size=10.6,co=ink,bold=False): return y+txt(st,L,y,ww,size,co,bold)+7
def heading(st,y):return y+txt(st,L,y,ww,14.4,ink,True)+7
def table(y,widths,rows):
 for j,row in enumerate(rows):
  fs=9.6 if j else 9.2
  h=max(txt(a,0,0,w-12,fs,bold=(j==0),draw=False) for a,w in zip(row,widths))+10
  box(L,y,ww,h,teal if j==0 else (pale if j%2 else white));x=L
  for a,w in zip(row,widths):
   txt(a,x+6,y+4,w-12,fs,white if j==0 else ink,j==0);x+=w
  box(L,y+h-.5,ww,.5,line);y+=h
 return y+10
def begin(page,label,title,lead):
 s.set_page_label(str(page));s.add_outline(cairo.PDF_OUTLINE_ROOT,title,'page='+str(page),cairo.PDFOutlineFlags.OPEN)
 txt('SharpStep   /   Unitree Go2',L,23,240,9,teal,True);txt('Эксперименты в симуляции   ·   06.12.2026',312,23,240,8.5,mut)
 box(L,44,ww,.7,line);y=56
 y+=txt(label,L,y,ww,10.3,teal,True)+4
 y+=txt(title,L,y,ww,23.8,ink,True)+8
 return wrap(lead,y,11.7,ink)
def end(pg,y,src):
 print(pg,y)
 assert y < 760,(pg,y)
 box(L,764,ww,.55,line)
 txt(src,L,771,ww,8,mut)
 txt('SharpStep   ·   Команды и геометрия кадра',L,808,360,8.3,mut);txt(str(pg)+' / 3',R-35,807,35,9,teal,True);c.show_page()
def callout(y,st):
 h=txt(st,0,0,ww-24,11,bold=True,draw=False)+18
 box(L,y,ww,h,pale);box(L,y,2.5,h,teal);txt(st,L+12,y+8,ww-24,11,ink,True)
 return y+h+10
y=begin(1,'Влияние команды на траекторию','Когда команда улучшает прогноз движения камеры?','До съёмки команда поворота улучшила прогноз вращения Go2. К концу считывания инерциальный датчик (IMU) уже зарегистрировал движение, и выигрыш от команды мал.')
y=wrap('108 кадров из 18 независимых стартов. В каждом старте Go2 продолжал поворот, останавливал его или поворачивал обратно. Взяты два кадра на манёвр. К одной и той же истории датчиков во втором варианте добавили заранее переданный план поворота.',y)
y=heading('Ошибка относительно записанной траектории',y)
rows=[['Когда доступны данные','Метрика RMSE ↓','Датчики','Датчики\n+ план','Снижение ошибки\n[95% ДИ]']]
for ph,lab in [('pre','До кадра'),('close','К концу считывания')]:
 for met,nam in [('deg','Вращение, °'),('mm','Перенос, мм'),('ordered','Проекция, px192')]:
  r=grid[ph+'-'+met]; digits=4 if (ph,met)==('close','deg') else 3
  diff,lo,hi=r['gain'];rows.append([lab,nam,f(r['sensor'],digits),f(r['plan'],digits),f(diff,digits)+' ['+f(lo,digits)+'; '+f(hi,digits)+']'])
y=table(y,[97,105,66,79,ww-347],rows)
y=wrap('Положение и ориентация заданы относительно центра кадра. Ошибки вращения и переноса рассчитаны в пяти позах за 20 мс. Ошибка проекции сравнивает положения 63 точек на глубине 1 м в 48 совпадающих моментах времени. px192 — пиксель при ширине изображения 192.',y,10)
y=callout(y,'В раннем прогнозе план уменьшил ошибку вращения на 18%, а ошибку положения проекций — на 29%. Для поступательной компоненты интервал включает ноль.')
y=heading('Какие данные видел предиктор',y)
y=wrap('Для раннего прогноза отсечка находится за 20–25 мс до центра кадра. Для поздней оценки она совпадает с концом интервала, через 10 мс после центра. IMU поступает с частотой 200 Гц без добавленной задержки, суставы — 50 Гц с задержкой 20 мс, контакты — 100 Гц с задержкой 5 мс.',y,10)
y=wrap('Сначала считаем RMSE внутри каждого старта, затем берём среднее по 18 стартам. Интервалы — парные 95%-е интервалы Стьюдента по стартам.',y,10)
end(1,y,'Источник: sharpstep-campaign-20261128/forecast-confirm, файлы PROTOCOL.md, frames.csv и results.json.\nОшибки переноса и вращения пересчитаны по исходным позам. Построчная проверка приведена на стр. 2.')
y=begin(2,'Эффект на тех же траекториях','Насколько уменьшается rolling shutter?','На те же 108 кадров наложена модель считывания сверху вниз за 20 мс. У каждой точки известны положение на плоскости в 1 м и время считывания её строки. Меняется только траектория, по которой точку возвращают в позу середины кадра.')
y=heading('Остаточная ошибка положения точки, px192 ↓',y)
mx=.91
parts=[('Без коррекции',grid['pre-raw']['sensor'],orange),('Датчики до кадра',grid['pre-corrected']['sensor'],blue),('Датчики + план до кадра',grid['pre-corrected']['plan'],teal),('Датчики к концу считывания',grid['close-corrected']['sensor'],blue),('Датчики + план к концу',grid['close-corrected']['plan'],teal),('Истинная траектория',0.,teal)]
for a,v,col in parts:
 txt(a,L,y,202,9.5,ink);xx=L+193;box(xx,y+5,245,.6,line)
 if v:box(xx,y+1,245*v/mx,9,col)
 else:box(xx,y+1,1.2,9,col)
 txt(f(v) if v else '< 10⁻⁸',xx+250,y-1,63,10,col,True);y+=22
y+=9
y=wrap('Ранний прогноз по датчикам убрал 52,4% исходной геометрической ошибки. Добавление плана увеличило эту долю до 65,7%. Разница между моделями равна 0,111 px192 (95% ДИ от 0,074 до 0,147). Улучшение есть на 17 из 18 стартов.',y,10.6)
y=wrap('К концу считывания доли составили 90,4% и 90,7%. Выигрыш от плана равен 0,0025 px192 [−0,0042; 0,0093]. При истинной траектории и известной плоскости остаток ограничен численной точностью проекции.',y,10.6)
y=heading('Проверка предиктора из эксперимента DeepBlind',y)
y=wrap('Для модели feature от 5 декабря проверили все 927 кадров с сильным движением из 18 тестовых семейств. К датчикам на конец считывания добавили команды корпуса, целевые углы суставов и пакет плана поворота.',y,10)
y=table(y,[ww-226,115,111],[['Траектория','Ошибка, px192 ↓','Убрано от исходной'],['Без коррекции',f(deep['raw']['sensor']),'—'],['Датчики',f(deep['corrected']['sensor'],4),'94,9%'],['Датчики + команды',f(deep['corrected']['plan'],4),'94,7%']])
y=wrap('С командами ошибка вращения изменилась с 0,0147° до 0,0151°, переноса — с 0,602 до 0,608 мм. Выигрыш по выравниванию равен −0,0018 px192 [−0,0039; +0,0003]. При свежих измерениях преимущество команд не подтвердилось. Все оценки получены до деблюра.',y,10)
end(2,y,'Дополнительный расчёт по архивным маршрутам, выполнен для этого отчёта. Положение строки решено итерационно по истинной позе.\nДанные DeepBlind: go2-deepblind-command-20261205, predictors/feature_-1.pt и geometry-results/fresh.csv.')
y=begin(3,'Проверка на изображениях','Что даёт истинная траектория на RGB-кадрах?','240 синтетических кадров 384 × 216, 10 маршрутов, сцена с объектами на разных расстояниях. Построчное считывание занимает 8 мс. Мгновенные строки без шума и смаза позволяют измерить именно геометрический эффект.')
y=heading('Те же изображения и один алгоритм выравнивания',y)
y=wrap('Для каждого пикселя в позе середины кадра вычисляем, откуда взять цвет в кадре с rolling shutter. Во всех вариантах коррекции совпадают модель проекции и билинейная интерполяция. Постоянная глубина 2 м позволяет выделить вклад траектории.',y,10.3)
rows=[['Траектория камеры','Глубина','Ошибка карты,\npx384 ↓','Убрано\nошибки','PSNR кадра,\nдБ ↑']]
for k,name,dep in [('raw','Без коррекции','—'),('A','Прогноз по командам','2 м'),('B','Прогноз по командам и датчикам','2 м'),('true_2m','Истинная траектория','2 м'),('true_depth','Истинная траектория','По пикселям')]:
 err,ps=rgb[k]; rows.append([name,dep,f(err,4),f(100*(1-err/rgb['raw'][0]),1)+'%',f(ps,2)])
y=table(y,[177,76,86,67,ww-406],rows)
y=callout(y,'При одинаковой глубине 2 м замена предсказанной траектории на истинную снизила остаточную ошибку с 0,1146 до 0,0545 px384, ещё на 52,5%. PSNR вырос с 32,06 до 32,47 дБ.')
y=wrap('Парный выигрыш по 10 маршрутам равен 0,0602 px384 (95% ДИ от 0,0403 до 0,0800). При известной глубине каждого пикселя и истинной позе карта совпадает с эталоном по построению. Ошибка RGB остаётся из-за интерполяции и различий в видимости точек.',y,10.5)
y=heading('Как читать сравнение',y)
y=wrap('Ошибка карты — среднее расстояние до эталонной координаты в пикселях при ширине 384, без 8 пикселей по краям. PSNR сравнивает весь кадр с резким изображением на середину считывания. Прогноз задаёт постоянную линейную и угловую скорость. Истинная поза берётся из симулятора для каждой строки.',y,10)
y=wrap('В этой серии предиктор использует данные до 14 мс после центра кадра. IMU, энкодеры и датчики контактов работают на 200 Гц без добавленной задержки. Выборка и длительность считывания отличаются от опыта на плоскости.',y,9.7)
end(3,y,'Источник: four-stage-rates-optics-v1/acquisitions/51…60.npz, geometry_audit.py и geometry-audit.json.\nВо вложениях PDF — код пересчёта и численные результаты. Данные и сравнения относятся к симуляции Go2.')
s.finish()
