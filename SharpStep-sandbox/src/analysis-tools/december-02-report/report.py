from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

here = Path(__file__).parent
for face, fn in [('D','DejaVuSans'), ('DB','DejaVuSans-Bold'), ('DI','DejaVuSans-Oblique'), ('H','DejaVuSerif'), ('HB','DejaVuSerif-Bold')]:
    pdfmetrics.registerFont(TTFont(face, '/usr/share/fonts/truetype/dejavu/' + fn + '.ttf'))
pdfmetrics.registerFontFamily('D', normal='D', bold='DB', italic='DI', boldItalic='DB')
c = Canvas(str(here/'final.pdf'), pagesize=A4, pageCompression=True, lang='ru-RU', pdfVersion=(1, 7))
c.setCreator('SharpStep')
c.setTitle('SharpStep. Как управляющая команда влияет на устранение смаза')
c.setAuthor('SharpStep')
c.setSubject('Парное исследование восстановления RGB и прогноза движения камеры на шагающем роботе Go2')
w,h=A4
L=38; R=w-L; W=R-L
ink='#172c31'; muted='#465e62'; accent='#00675f'; rule='#bccdca'; pale='#eaf4f1'; neutral='#f3f6f5'; white='#ffffff'
def box(x,y,ww,hh,fill):
    c.setFillColor(colors.HexColor(fill)); c.rect(x,h-y-hh,ww,hh,fill=1,stroke=0)
def line(x,y,x2,y2,stroke=rule,sw=.6):
    c.setLineWidth(sw); c.setStrokeColor(colors.HexColor(stroke)); c.line(x,h-y,x2,h-y2)
def pp(s,sz,lead,face='D',color=ink,align=TA_LEFT):
    return Paragraph(s, ParagraphStyle('p',fontName=face,fontSize=sz,leading=lead,textColor=colors.HexColor(color),
        alignment=align,spaceBefore=0,spaceAfter=0,splitLongWords=0,allowWidows=1,allowOrphans=1))
def draw(p,x,y,ww):
    _,hh=p.wrap(ww,1000); p.drawOn(c,x,h-y-hh); return y+hh
def para(y,s,sz=10.05,lead=14.7,x=L,ww=W,face='D',color=ink,align=TA_LEFT):
    return draw(pp(s,sz,lead,face,color,align),x,y,ww)
def heading(y,s):
    print('section',s,round(y),flush=True)
    return para(y,s,15.2,19.5,face='HB')+5
def small(y,s):
    return para(y,s,8.65,12.15,color=muted)
def link(url,label):
    return f'<a href="{url}" color="{accent}"><u>{label}</u></a>'
def tagtext(y,s):
    return para(y,s,8.65,11.7,face='DB',color=accent)
def page(i,section,title):
    c.bookmarkPage('p'+str(i)); c.addOutlineEntry(section,'p'+str(i),level=0)
    para(24,'SharpStep',12,15,face='DB',color=accent)
    para(27,section+'  /  2 декабря 2026',8.4,11,color=muted,align=TA_RIGHT)
    line(L,46,R,46,accent,.9)
    return para(60,title,23.2,29.3,face='HB')+11
def finish(i,y):
    print('page',i,'end',round(y,1),'footer',808,flush=True)
    if y>792: raise RuntimeError(f'page {i} overfull: {y:.2f}')
    line(L,807,R,807)
    para(814,'SharpStep   /   Восстановление изображения на шагающем роботе',8.05,10,color=muted)
    para(813,f'{i} / 3',8.6,11,face='DB',color=accent,align=TA_RIGHT)
    c.showPage()
def inset(y,text):
    p=pp(text,10.15,15); _,hh=p.wrap(W-27,1000)
    box(L,y,W,hh+19,pale);box(L,y,2.4,hh+19,accent)
    draw(p,L+13,y+9,W-27);return y+hh+19

def table(y,widths,headers,rows,*,align=None,bold_rows=(),rowfont=9.4,rowlead=13,py=6,
          headfont=8.05,headlead=10.8,headpy=5,shade_rows=()):
    assert abs(sum(widths)-W)<.01
    if align is None: align=[TA_LEFT]*len(widths)
    def row(y,values,header,index):
        size,leading,pad=(headfont,headlead,headpy) if header else (rowfont,rowlead,py)
        chunks=[pp(s,size,leading,'DB' if header or index in bold_rows else 'D',
                   white if header else ink,alignment) for s,alignment in zip(values,align)]
        heights=[p.wrap(ww-14,1000)[1] for p,ww in zip(chunks,widths)]
        height=max(heights)+pad*2
        if header: box(L,y,W,height,accent)
        elif index in shade_rows: box(L,y,W,height,pale)
        elif index%2==1: box(L,y,W,height,neutral)
        x=L
        for p,ww,th in zip(chunks,widths,heights):
            draw(p,x+7,y+(height-th)/2,ww-14);x+=ww
        if not header: line(L,y+height,R,y+height)
        return y+height
    y=row(y,headers,True,-1)
    for i,vals in enumerate(rows): y=row(y,vals,False,i)
    return y

y=page(1,'Вопрос и метод','Как управляющая команда влияет<br/>на устранение смаза')
y=para(y,'При повороте шагающего робота Go2 одна деталь сцены за время выдержки попадает в несколько пикселей. Мы проверили, помогает ли заранее полученная команда поворота восстановить изображение, если алгоритм уже получает кадр и показания датчиков.')+11
y=inset(y,'На 54 кадрах быстрых поворотов в симуляции добавление команды к тем же датчикам повысило PSNR с <b>27,277 до 27,306 дБ</b> при настроенной силе коррекции. Парный выигрыш составил <b>+0,029 дБ</b> (95% ДИ от +0,002 до +0,056).')+14
y=heading(y,'Как работает SharpStep')
stages=[
  ('До экспозиции','Инерциальный модуль (IMU), положения и скорости 12 суставов и контакты ног дают прогноз пяти поз камеры. Вторая версия прибавляет обученную поправку по плану угловой скорости корпуса.'),
  ('После экспозиции','По пяти позам строим локальный след смаза. Фильтр Винера обращает смаз, а свёрточная сеть уточняет результат по RGB. При калибровке модель смешивает этот результат с очищенным от шума RGB для каждого участка.'),
  ('Проверка','Для одного снимка и одних весов меняем источник прогноза. Сравниваем выход с резким кадром симулятора в середине выдержки. Чем выше PSNR в децибелах, тем меньше ошибка RGB.')
]
for i,(label,desc) in enumerate(stages):
    line(L,y,R,y)
    a=para(y+5,label,9.3,13,face='DB',x=L+2,ww=109,color=accent)
    b=para(y+5,desc,9.35,13.2,x=L+118,ww=W-119)
    y=max(a,b)+5
line(L,y,R,y);y+=13
y=heading(y,'Один кадр быстрого разворота')
keys=['raw','cal_sensor','cal_command_sensor','sharp']
panel_labels=['Смазанный вход','По датчикам','Датчики и команда','Резкий эталон']
panel_scores=['29,267 дБ','29,622 дБ','29,722 дБ','Симулятор']
gap=5.5; pw=(W-3*gap)/4; ph=pw*216/384; ch=pw*64/104
for i,(key,label,sc) in enumerate(zip(keys,panel_labels,panel_scores)):
    x=L+i*(pw+gap)
    para(y,label,8.65,11,face='DB',x=x,ww=pw)
    t=y+14
    c.drawImage(str(here/(key+'.png')),x,h-t-ph,pw,ph)
    x0=x+pw*240/384; y0=t+ph*8/216; rw=pw*104/384; rh=ph*64/216
    c.setStrokeColor(colors.white);c.setLineWidth(1.05);c.rect(x0,h-y0-rh,rw,rh,stroke=1,fill=0)
    c.setStrokeColor(colors.HexColor('#243b3b'));c.setLineWidth(.38);c.rect(x0-.6,h-y0-rh-.6,rw+1.2,rh+1.2,stroke=1,fill=0)
    t+=ph+3
    c.drawImage(str(here/(key+'-crop.png')),x,h-t-ch,pw,ch)
    para(t+ch+3,sc,8.3,11,x=x,ww=pw,color=muted)
y+=14+ph+3+ch+17
y=small(y,'Кадр 49, первая из девяти стартовых ситуаций, ветвь разворота. Внизу увеличен один участок, выбранный по контурам входного снимка. PSNR рассчитан по целому кадру.')+13
y=heading(y,'Что добавляет SharpStep')
y=para(y,'Kim и Ueda оценивали смаз по командам привода и динамике одноосевой камеры (2015). Патент US11472036B2 описывает расчёт ядра смаза по плану робота. Gültekin и Saranlı восстанавливали кадры шагающего SensoRHex по изображениям и инерциальным данным. SharpStep измеряет, сколько даёт доступ к плану при одинаковой истории датчиков на разных исполненных поворотах. '
  +link('https://doi.org/10.1177/0278364914557968','Kim и Ueda')+' · '+link('https://patents.google.com/patent/US11472036B2/en#claims','Патент, пп. 1 и 10')+' · '+link('https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2018.6678','SensoRHex'),9.15,13)
finish(1,y)

y=page(2,'Парные результаты','Что изменила команда на 54 кадрах')
y=para(y,'Девять независимых стартов, три действия с каждого старта (продолжить, прекратить или развернуть поворот), две ранние экспозиции на действие. Глобальный затвор, выдержка 20 мс, 384 × 216 пикселей, фотонный шум и шум считывания в симуляции.')+6
y=para(y,'План приходил за 55 мс до исполнения. IMU работала на 10 Гц, энкодеры суставов на 50 Гц, датчики контакта на 100 Гц. Задержка доставки составляла соответственно 20, 20 и 5 мс. Прогнозы с планом и без него фиксировали в один момент до открытия затвора.')+9
y=heading(y,'Один восстановитель с командой и без неё')
y=table(y,[164,80,78,W-322],['Вариант SharpStep','Без команды,<br/>дБ','С командой,<br/>дБ','Прирост с командой, дБ<br/>(95% ДИ)'],[
 ['Геометрическая поправка<br/>по восьми точкам','26,791','26,889','+0,098  [+0,047…+0,149]'],
 ['Фильтр Винера и сеть,<br/>полная коррекция','26,231','26,709','+0,478  [+0,073…+0,883]'],
 ['Та же сеть, калиброванная<br/>сила коррекции','27,277','27,306','+0,029  [+0,002…+0,056]']
],align=[TA_LEFT,TA_RIGHT,TA_RIGHT,TA_RIGHT],shade_rows=(2,),py=3.8)
y+=7
y=small(y,'В каждой строке совпадают кадры, датчики и веса восстановителя. Полная коррекция дала прирост от команды в 8 из 9 семейств. Обе версии уступили фильтру шума (27,203 дБ). Калибровка повысила PSNR обеих версий. После неё команда помогла в 6 из 9 семейств.')+11
y=heading(y,'Сравнение с готовыми методами на тех же кадрах')
y=table(y,[124,167,59,W-350],['Метод','Что получает метод','PSNR,<br/>дБ','SharpStep с командой<br/>минус метод, дБ (95% ДИ)'],[
 ['DeepBlind','RGB, авторские веса','28,364','−1,058  [−1,385…−0,731]'],
 ['DeepGyro','RGB и гироскоп, авторские веса','28,165','−0,859  [−1,170…−0,547]'],
 ['SharpStep с командой','RGB, датчики и план','27,306','0  (точка отсчёта)'],
 ['SharpStep только RGB','RGB, обучена отдельно','27,297','+0,009  [−0,030…+0,048]'],
 ['Photon (SharpStep)','Локальный фильтр шума RGB','27,203','+0,104  [−0,003…+0,211]'],
 ['DeepGyro-Go2','DeepGyro, дообучен проектом','27,051','+0,255  [+0,158…+0,351]'],
 ['Смазанный вход','RGB до обработки','26,952','+0,354  [+0,227…+0,481]'],
],align=[TA_LEFT,TA_LEFT,TA_RIGHT,TA_RIGHT],rowfont=8.65,rowlead=11.8,py=3.45,shade_rows=(2,))
y+=7
y=small(y,'DeepBlind и DeepGyro — свёрточные сети Mustaniemi и соавт. (WACV 2019). Здесь заново оценены авторские веса в переносе на Go2. DeepGyro получает гироскопические измерения, доставленные к концу выдержки. '
 +link('https://oulurepo.oulu.fi/handle/10024/24656','Статья')+' · '+link('https://github.com/jannemus/DeepGyro','Код и веса'))+6
y=small(y,'При общей шкале RGB 0–255 авторские сети опередили SharpStep. Для сравнения с нашей сетью только по RGB интервал включает ноль. Растяжение яркости каждого снимка при сохранении PNG, как в авторском примере, даёт DeepBlind 26,330 дБ и DeepGyro 26,152 дБ и меняет порядок методов.')+10
y=inset(y,'<b>Как читать интервалы.</b> PSNR усреднён внутри старта. Для девяти парных разностей приведён 95%-й доверительный интервал (ДИ) Стьюдента без поправки за число сравнений. После просмотра выборки добавили калибровку. Её результат требует независимого повтора.')
finish(2,y)

y=page(3,'Механизм и условия','От прогноза к качеству кадра')
y=heading(y,'Прогноз движения камеры')
y=para(y,'Сравнили прогноз следа за выдержку с траекторией камеры в симуляторе по 63 лучам на глубине 1 м. Ошибка дана в пикселях изображения шириной 192 пикселя. Меньше — точнее.')+7
y=table(y,[167,82,82,W-331],['Выборка, выдержка 20 мс','Без плана,<br/>пикс.','С планом,<br/>пикс.','Снижение ошибки, пикс.<br/>(95% ДИ)'],[
 ['Те же 54 кадра, IMU 10 Гц','0,579','0,475','0,104  [0,064…0,144]'],
 ['Новые 108 экспозиций,<br/>18 семейств, IMU 200 Гц','0,419','0,302','0,116  [0,078…0,155]']
],align=[TA_LEFT,TA_RIGHT,TA_RIGHT,TA_RIGHT],py=5)
y+=7
y=para(y,'Во второй серии ошибка уменьшилась на <b>27,8%</b> относительно прогноза по тем же датчикам без плана (0,11645 / 0,41865). Прогноз улучшился в 17 из 18 семейств. На тех же 18 семействах простая модель поворота первого порядка по плану дала сходную ошибку, 0,298 пикселя. К закрытию затвора выигрыш исходного прогноза от плана сократился до 0,002 пикселя [−0,005…+0,009].')+12
y=heading(y,'Что дала новая архитектура')
y=para(y,'На 39 из 150 кадров с большим движением (10 маршрутов, порог выбран на обучении) прежняя трёхкадровая сеть с истинной траекторией дала <b>26,903 дБ</b>. Фильтр Винера с новой сетью и большей долей быстрых движений в обучении дал <b>28,512 дБ</b> на том же входе. Прирост +1,609 дБ [1,193…2,024] включает изменение обучения.')+6
y=para(y,'При фиксированных весах новой сети истинная траектория вместо нулевой дала +1,626 дБ [1,221…2,031]. Этот опыт измеряет чувствительность сети к точности движения.')+8
y=heading(y,'Режимы, в которых результат меняется')
y=para(y,'<b>Обычная ходьба.</b> На 150 кадрах десяти маршрутов добавление суставных целей к тем же датчикам изменило PSNR с 33,749 до 33,290 дБ, разность −0,458 дБ [−1,164…+0,247]. От серии быстрых поворотов отличались также тип команды и шум, что мешает выделить влияние скорости.')+6
y=para(y,'<b>Ускорение и затвор.</b> На 384 кадрах ускорения из 48 стартов прежняя трёхкадровая сеть с командами корпуса и суставов выиграла у версии по тем же датчикам +0,503 дБ [0,303…0,713] при выдержке 20 мс и построчном считывании 10 мс. На тех же ускорениях с глобальным затвором разность −0,0002 дБ [−0,009…+0,008]. По всем 1 344 кадрам с построчным считыванием выигрыш +0,054 дБ [−0,075…+0,165].')+6
y=para(y,'<b>Исполнение команды.</b> При скрытой отмене манёвра в 36 семействах добавление принятого плана увеличило ошибку проекции через 100 мс с 2,538 до 5,345 пикселя при ширине 192.')+8
y=inset(y,'<b>Проверка на роботе.</b> На реальных ANYmal и Go2-W измерены движение и соответствия точек. Для проверки качества RGB нужен независимый синхронный резкий эталон. На новых поворотах следует сравнить версии с командой и без неё при одинаковых свете, выдержке и восстановителе.')+7
y=small(y,'Во вложениях PDF — покадровая таблица scores.csv и каталог experiments.html с протоколами, результатами других серий и источниками.')
finish(3,y)
from reportlab.pdfbase.pdfdoc import PDFArray, PDFDictionary, PDFName, PDFStream, PDFString, PDFZCompress
attachments = [
    (here/'experiments.html', '/text#2Fhtml', 'Каталог экспериментов и источники'),
    (Path('/home/robotics/humanoid_ws/projects/SharpStep-sandbox/runs/turn-deblur-author-comparison-20261202/scores.csv'),
     '/text#2Fcsv', 'Покадровый PSNR на 54 одинаковых экспозициях'),
]
names=[]
for file, mime, description in attachments:
    data=file.read_bytes()
    attrs=PDFDictionary({'Type':PDFName('EmbeddedFile'), 'Subtype':mime, 'Params':PDFDictionary({'Size':len(data)})})
    stream=c._doc.Reference(PDFStream(attrs, data, filters=[PDFZCompress]))
    filename=PDFString(file.name)
    attrs=PDFDictionary({'Type':PDFName('Filespec'), 'F':filename, 'UF':filename,
                         'Desc':PDFString(description), 'EF':PDFDictionary({'F':stream,'UF':stream})})
    names.extend([filename,c._doc.Reference(attrs)])
tree=c._doc.Reference(PDFDictionary({'Names':PDFArray(names)}))
c._doc.Catalog.Names=PDFDictionary({'EmbeddedFiles':tree})
c.save()
