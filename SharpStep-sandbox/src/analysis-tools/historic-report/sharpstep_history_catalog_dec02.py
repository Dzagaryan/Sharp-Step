from pathlib import Path
from collections import Counter
import os, re, zipfile, posixpath
from urllib.parse import quote,unquote
from xml.etree import ElementTree as E

root=Path('/home/robotics/humanoid_ws/projects')
orig=root/'SharpStep'; box=root/'SharpStep-sandbox'; runs=box/'runs'
campaigns=[runs/('sharpstep-campaign-'+d) for d in ('20261128','20261130')]
a,b=campaigns; downloads=Path('/home/robotics/Downloads')
stage=[]
def step(date,name,finding,source):stage.append([date,name,finding,source])
step('04.11.2026','Исходная концепция','Предсказать траекторию камеры, выбрать момент и параметры экспозиции, исправить смаз и построчное искажение. Финальные задачи — VO, SLAM и детекция.',orig/'sources/03-shoot-between-steps-proprioceptive-deblur.md')
step('21.11','Первое лабораторное задание','Начать с проверки предсказуемости позы на коротком горизонте. Когда запуск симулятора был недоступен, использовали архив движения.',orig/'Codex-conversation.md')
step('21.11','Первый численный результат','AMP, 77 поз, 73 момента прогноза. У постоянной скорости на 100 мс ошибка положения 21,75 мм и ориентации 3,21°.',orig/'runs/amp_humanoid_walk/baseline.json')
step('21.11','PhysX, H1 и Go2','Проверка среды, короткая ходьба, разделение прогонов для обучения и теста. На простых прямых Go2 ошибка положения через 100 мс упала с 27,96 до 5,15 мм.',box/'README.md')
step('21.11','Планировщик затвора','20 мс, 10 кадров/с. На основном независимом тесте p95 смаза 0,714 → 0,688 px при добавлении ног к IMU и команде. Сильный реактивный гироскоп существенно уменьшил разрыв.',runs/'novelty-confirmation-v1/metrics.json')
step('21.11','Реальные записи JEPLO, OctoSense и GrandTour','Проверки охватывали прогноз движения, выбор готовых стереопар и прогноз смаза по независимому гироскопу. Влияние дополнительных датчиков менялось от маршрута к маршруту.',box/'README.md')
step('22.11','Обновлённая постановка','Команда контроллера как источник информации сверх датчиков. Вопрос о более раннем готовом кадре наряду с вопросом о качестве.',downloads/'03-sharpstep-plan-2026-11-22.md')
step('22–25.11','Парный набор размытия и построчного считывания','В выдаче для команды 39 клипов, 33 исходные записи движения, 6 435 времён и четыре изображения на каждое время. Физика робота и оптический эталон синтетические.',downloads/'SharpStep-Go2/SharpStep-Go2-Team-Deblur-v1/README.EN-RU.txt')
step('22–25.11','Команды, ожидание и контроль по чужому манёвру','Сравнили команды корпуса и суставов, задержки, сдвинутые события, стоимость ожидания и точную траекторию. На 48 seed при номинальных датчиках верхняя граница эффекта на трек 0,0064 px192.',downloads/'SharpStep-Go2/SharpStep-Go2-Team-Deblur-v1/RETROSPECTIVE.EN-RU.txt')
step('25.11','Корпус для глобального затвора','6 диагностических сценариев и отдельная серия 60 траекторий по 150 кадров, 9 000 пар с геометрией и глубиной, разбиение 40/10/10.',runs/'go2-gs-corpus-v1/render-readme.md')
step('25–26.11','От оптической метрики к реальному такту актора','Немедленная обработка, последнее доступное измерение и обязательное ожидание новых пакетов. Сравнение на общей экспозиции и на собственной траектории. Доставка в привод проверялась по ID кадра.',box/'FOUR_STAGE_MOTOR_PROGRESS.md')
step('26.11','Восстановление по сравнению с собственным входом','На 12 новых стартах POST выиграл 0,0407 px192 у своего RAW, 3 633 видимые точки. Это эффект всей обработки в отдельном режиме.',runs/'north-star-post-vs-raw-confirm-v1/README.md')
step('26–28.11','Обучение восстановителя','Проверили силу коррекции, обучение на прогнозируемом движении, направление тяжёлого смаза и сети с геометрической подсказкой.',runs/'gs20-estimated-motion-training-v1/README.md')
step('28.11','Независимые симуляционные развилки и физические миссии','18 новых семейств Go2. На 14 миссиях ANYmal преимущество свежей команды по вращению гораздо выше после изменения уставки. Для RGB изучили специалистов, конкурентов, оптику и использование результата.',a/'RESULTS.md')
step('30.11–01.12','Содержание, время получения и исполнение команды','Трёхосевые уставки, исполнение и отмена, статус арбитра, низкоуровневые уставки и дубликаты пакетов. Сильнейший эффект при свежем изменении и на поворотах.',b/'ARTICLE.md')
step('30.11–01.12','Реальные пиксели','Последняя команда за 50 мс до назначенного кадра дала +0,0018 px480 на 2 396 парах в четырёх поездках. Привязка к событиям дала отдельный, локальный эффект.',b/'physical-image-command/README.md')
step('30.11–01.12','Оптика, движение и глубина','Сравнили методы совмещения кадров, движение объектов, доступную одометрию, истинную траекторию, модель затвора и построчной засветки.',b/'RESULTS.md')
step('30.11–01.12','Реалистичный цвет и обучение','Шум, Bayer RAW12, разная освещённость, независимые сцены, многокадровая сеть, традиционные методы. Сравнение качества цвета, геометрии и срока на общем входе.',b/'cfa-independent/README.md')
step('30.11–01.12','Управление усилением','При моделировании камеры фиксировали фотоны и выдержку. При резком изменении освещения выбор усиления дал +0,704 дБ к лучшему фиксированному варианту в контрольных окнах.',b/'sensor-gain/README.md')
step('30.11–01.12','Полезность к моменту действия','Проверили поиск точек, наведение, приводы, стереопары, чтение ID, окна пригодности, потерянные кадры и нагрузку на CPU.',b/'RESULTS.md')
step('30.11–01.12','Непрерывная физическая одометрия','80 секунд Go2-W. Конечная ошибка базовой зрительной траектории 8,26 м, с восстановителем 9,39 м, с выравниванием локального контраста 7,49 м. Колёсные энкодеры дали больший выигрыш.',b/'physical-continuous-vo/README.md')
step('01.12','Проверка доказательств и оставшиеся границы','Зафиксированы положительные результаты и пределы. Совместное выполнение целевого качества, срока и моторного эффекта на физическом роботе остаётся открытым.',b/'claim-ledger/CAMPAIGN-ACCEPTANCE.md')

skip={'.git','.ruff_cache','__pycache__','node_modules','site-packages','runtime-dependencies','third_party','vendor'}
def clean(t):
 t=re.sub(r'\[([^\]]+)\]\((?:<[^>]+>|[^)]*)\)',r'\1',t)
 t=re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]','',t)
 return ' '.join(t.replace('**','').replace('`','').split())
def metatext(p):
 if not p or p.suffix.lower() not in {'.md','.txt'}:return ('','')
 t=p.read_text(errors='replace')[:24000].splitlines()
 title=next((x.strip('# ') for x in t if x.startswith('# ')), next((x.strip() for x in t if x.strip()),''))
 lead=next((clean(x) for x in t if len(x.strip())>=65 and not x.startswith(('#','|','~~~','```','!','[','    ','/','python ','cd ','$')) and len(clean(x))>=60),'')
 if len(lead)>440:lead=lead[:437].rsplit(' ',1)[0]+'…'
 return clean(title)[:250],lead
def filesort(p):
 order=('RESULTS.md','README.md','render-readme.md','FINDINGS.md','RESULT.md','REPORT.md','CAMPAIGN.md','PROTOCOL.md','DESIGN.md','REGISTRATION.md','results.json','test-results.json','result.json','metrics.json','baseline.json','validation-result.json','report.json','summary.json','manifest.json','design.json','README.EN-RU.txt','inputs.sha256','isaac.log')
 score=order.index(p.name) if p.name in order else (200 if p.suffix.lower()=='.md' else 300)
 return score,p.name.lower()
def source(p):
 files=sorted((f for f in p.iterdir() if f.is_file() and (f.suffix.lower() in ('.md','.json') or f.name in ['isaac.log','inputs.sha256'])),key=filesort)
 return files[0] if files else p
def label(p):
 for c,d in zip(campaigns,['Кампания 28.11','Кампания 30.11–01.12']):
  if p.is_relative_to(c): return d
 return 'Архив серий и прогонов'
def keypath(p):return str(p.relative_to(runs)) if p.is_relative_to(runs) else str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
branches=[]
for c in campaigns:
 for p in sorted(c.iterdir()):
  if p.is_dir() and p.name not in skip:
   f=source(p);title,lead=metatext(f); branches.append([label(p),p.name,title,lead,f])
top=[]
for p in [orig/'runs/amp_humanoid_walk']+[q for q in sorted(runs.iterdir()) if q.is_dir() and q.name not in skip]:
 f=source(p);title,_=metatext(f); top.append([label(p) if p.is_relative_to(runs) else 'Первый офлайн-прогон',keypath(p),title or 'Архив первичных файлов',f])
docs=[]; results=[]
def doc(f,group,context):
 title,lead=metatext(f); docs.append([group,context,f.name,title,lead,f])
for w,ds,fs in os.walk(runs):
 ds[:]=sorted(q for q in ds if q not in skip)
 p=Path(w)
 for f in sorted(fs):
  if f.lower().endswith('.md'):doc(p/f,label(p),keypath(p))
 resultfiles=[p/f for f in fs if f.endswith('.json') and re.search(r'(^|[-_])(results?|metrics|summary|scores|bounds|baseline)([-_]|\.json$)',f,re.I)]
 if resultfiles:
  resultfiles.sort(key=filesort);results.append([label(p),keypath(p),len(resultfiles),', '.join(i.name for i in resultfiles), resultfiles[0]])
guides={s[-1] for s in stage if s[-1].suffix.lower() in {'.md','.txt'} and not s[-1].is_relative_to(runs)}
guides.update(box.glob('*.md'));guides.update([orig/'README.md',box/'restoration/README.md',downloads/'06-sharpstep-simulation-data-request.md',downloads/'SharpStep-Go2/SharpStep-Go2-Team-Deblur-v1/VERIFICATION.json',orig/'sources/SharpStep_Working_Draft.pdf',box/'SharpStep-interim-report-2026-11-21.pdf'])
for f in sorted(guides):doc(f,'Сводки и исходные материалы',keypath(f.parent))
results.insert(0,['Первый офлайн-прогон','SharpStep/runs/amp_humanoid_walk',1,'baseline.json',orig/'runs/amp_humanoid_walk/baseline.json'])
notes=[
 ['Как пользоваться','В «Хронологии» приведены вехи с первоисточниками. Точные сравнения и доверительные интервалы смотрите в отчёте каждой серии.'],
 ['Ветки кампаний',f'{len(branches)} непосредственных подкаталогов двух поздних кампаний. Здесь есть разработка, проверки, аудит и инженерные испытания.'],
 ['Каталоги запусков',f'{len(top)} записей. Это оригинальный AMP и все верхние каталоги sandbox/runs, кроме кэша .ruff_cache. Серии, повторы и сводки имеют разные масштабы.'],
 ['Документы',f'{len(docs)} документов. Включены все Markdown-файлы дерева runs за исключением кэшей и зависимостей, а также исходный черновик, промежуточный отчёт и выбранные материалы команды. Выдержки показывают начало описания, которое иногда сообщает только постановку опыта.'],
 ['Численные итоги',f'{len(results)} каталогов с JSON-файлом, в имени которого есть result, results, metrics, summary, scores, bounds или baseline как отдельная часть. Для ряда запусков итог хранится в родительской папке или в CSV.'],
 ['Единица анализа','Миссия, симуляционный старт, серия родственных манёвров, окно времени и отдельный пиксель дают разные единицы наблюдения. Количество папок, сравнений и кадров нельзя складывать в число независимых опытов.'],
 ['Граница архива','Снимок основных архивов проекта на 02.12.2026. Ссылки открывают локальные источники относительно расположения книги. Временные файлы, сторонние библиотеки и внешние неопубликованные прогоны не инвентаризировались.'],
 ['Обозначения','px192 и px480 — ошибки координаты после приведения ширины изображения к 192 или 480 пикселям. PSNR в дБ измеряет близость к резкому эталону. EPE — расстояние от предсказанного положения точки до эталонного. p95 — 95-й процентиль.']]
tables=[('О книге',['Раздел','Содержание'],notes,[26,125]),('Хронология',['Период','Этап','Результат или назначение','Источник'],stage,[20,47,105,34]),('Ветки кампаний',['Кампания','Каталог','Название в источнике','Начало описания в источнике','Источник'],branches,[27,39,58,98,30]),('Каталоги запусков',['Группа','Каталог относительно runs, либо проекта','Описание','Источник или каталог'],top,[28,77,82,32]),('Документы',['Группа','Расположение','Файл','Заголовок в источнике','Начало описания в источнике','Источник'],docs,[28,82,38,66,100,34]),('Численные итоги',['Группа','Расположение','Файлов','Названия файлов','Открыть первый файл'],results,[28,86,11,82,40])]

N='http://schemas.openxmlformats.org/spreadsheetml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'; P='http://schemas.openxmlformats.org/package/2006/relationships'; CT='http://schemas.openxmlformats.org/package/2006/content-types'
def elem(t,**attrs):return E.Element(t,attrs)
def sub(parent,tag,**attrs):return E.SubElement(parent,tag,attrs)
def xml(q):return E.tostring(q,encoding='utf-8',xml_declaration=True)
def rels(pairs):
 base=elem('Relationships',xmlns=P)
 for i,(type_,target,external) in enumerate(pairs,1):
  x=sub(base,'Relationship',Id='rId'+str(i),Type=R+'/'+type_,Target=target)
  if external:x.set('TargetMode','External')
 return xml(base)
out=box/'SharpStep-experiment-history-2026-12-02.xlsx'
styles=elem('styleSheet',xmlns=N)
fonts=sub(styles,'fonts',count='3')
for i,col in enumerate(('172934','FFFFFF','0B5681')):
 f=sub(fonts,'font');sub(f,'sz',val='11');sub(f,'color',rgb='FF'+col);sub(f,'name',val='Aptos')
 if i==1:sub(f,'b')
 if i==2:sub(f,'u')
fills=sub(styles,'fills',count='3')
for pattern in ('none','gray125','solid'):
 f=sub(sub(fills,'fill'),'patternFill',patternType=pattern)
 if pattern=='solid':sub(f,'fgColor',rgb='FF164550');sub(f,'bgColor',indexed='64')
bd=sub(sub(styles,'borders',count='1'),'border')
for s in ('left','right','top','bottom','diagonal'):sub(bd,s)
sub(sub(styles,'cellStyleXfs',count='1'),'xf',numFmtId='0',fontId='0',fillId='0',borderId='0')
xfs=sub(styles,'cellXfs',count='3')
for i in range(3):
 x=sub(xfs,'xf',numFmtId='0',fontId=str(i),fillId=('2' if i==1 else '0'),borderId='0',xfId='0',applyAlignment='1',applyFont='1',applyFill='1')
 sub(x,'alignment',vertical='center' if i==1 else 'top',wrapText='1')
sub(sub(styles,'cellStyles',count='1'),'cellStyle',name='Normal',xfId='0',builtinId='0')
wb=elem('workbook',xmlns=N); book_sheets=sub(wb,'sheets');ct=elem('Types',xmlns=CT)
sub(ct,'Default',Extension='rels',ContentType='application/vnd.openxmlformats-package.relationships+xml');sub(ct,'Default',Extension='xml',ContentType='application/xml')
for f,type_ in [('workbook','sheet.main'),('styles','styles')]:sub(ct,'Override',PartName='/xl/'+f+'.xml',ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.'+type_+'+xml')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('_rels/.rels',rels([('officeDocument','xl/workbook.xml',False)]))
 for k,(name,headers,rows,widths) in enumerate(tables,1):
  s=elem('worksheet',xmlns=N);view=sub(sub(s,'sheetViews'),'sheetView',workbookViewId='0');sub(view,'pane',ySplit='1',topLeftCell='A2',activePane='bottomLeft',state='frozen');sub(view,'selection',pane='bottomLeft',activeCell='A2',sqref='A2')
  cols=sub(s,'cols')
  for j,w in enumerate(widths,1):sub(cols,'col',min=str(j),max=str(j),width=str(w),customWidth='1')
  data=sub(s,'sheetData');links=[]
  for i,rec in enumerate([headers]+rows,1):
   row=sub(data,'row',r=str(i),ht=str(34 if i==1 else (86 if k in (3,5) else 60 if k in (1,2) else 40)),customHeight='1')
   for j,val in enumerate(rec):
    ref=chr(65+j)+str(i);style=1 if i==1 else 0
    if isinstance(val,Path):
     assert val.exists(),val
     links.append((ref,quote(os.path.relpath(val,out.parent),safe='/._-~')+('/' if val.is_dir() else '')))
     val=val.name;style=2
    if isinstance(val,int):
     c=sub(row,'c',r=ref,s=str(style));sub(c,'v').text=str(val)
    else:
     c=sub(row,'c',r=ref,s=str(style),t='inlineStr');sub(sub(c,'is'),'t').text=re.sub('[\x00-\x08\x0b\x0c\x0e-\x1f]','',str(val))
  sub(s,'autoFilter',ref=f'A1:{chr(64+len(headers))}{len(rows)+1}')
  if links:
   ln=sub(s,'hyperlinks')
   for j,(ref,target) in enumerate(links,1):
    sub(ln,'hyperlink',ref=ref,**{'{'+R+'}id':'rId'+str(j)})
   z.writestr(f'xl/worksheets/_rels/sheet{k}.xml.rels',rels([('hyperlink',t,True) for _,t in links]))
  sub(book_sheets,'sheet',name=name,sheetId=str(k),**{'{'+R+'}id':'rId'+str(k)})
  sub(ct,'Override',PartName=f'/xl/worksheets/sheet{k}.xml',ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml')
  z.writestr(f'xl/worksheets/sheet{k}.xml',xml(s))
 z.writestr('xl/workbook.xml',xml(wb));z.writestr('xl/styles.xml',xml(styles));z.writestr('[Content_Types].xml',xml(ct))
 z.writestr('xl/_rels/workbook.xml.rels',rels([('worksheet',f'worksheets/sheet{i}.xml',False) for i in range(1,len(tables)+1)]+[('styles','styles.xml',False)]))
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None
 for n in z.namelist():
  q=E.fromstring(z.read(n))
  if n.startswith('xl/worksheets/_rels'):
   for x in q:assert (out.parent/unquote(x.attrib['Target'])).exists(),x.attrib
 for k,(_,h,rows,_) in enumerate(tables,1):
  q=E.fromstring(z.read(f'xl/worksheets/sheet{k}.xml'));assert len(q.findall('.//{'+N+'}row'))==len(rows)+1
print(out, out.stat().st_size,[(n,len(rows)) for n,h,rows,w in tables])
