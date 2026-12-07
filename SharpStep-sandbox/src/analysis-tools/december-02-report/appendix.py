from pathlib import Path
import hashlib
import html
import json
import re
from urllib.parse import quote

work = Path(__file__).parent
root = Path('/home/robotics/humanoid_ws')
prefix = 'projects/SharpStep-sandbox/runs/'
run = 'turn-deblur-author-comparison-20261202/'
base = 'go2-published-baselines.uqFOEQkd/'
forecast = 'sharpstep-campaign-20261128/forecast-confirm/'
dynamics = 'sharpstep-campaign-20261128/dynamics-baseline/'
src = (root/'exports/experiments.html').read_text()
m = re.search(r'(<script[^>]+id="payload"[^>]*>)(.*?)(</script>)', src, re.S)
payload = json.loads(m.group(2))
old = {row[0]:row for row in payload['docs']}
titles = {
    run+'scores.csv':'54 экспозиции. Покадровый PSNR SharpStep, DeepBlind и DeepGyro',
    run+'result.json':'Средний PSNR и парные интервалы на девяти стартах',
    run+'protocol.json':'Протокол прямого сравнения и хеши весов',
    run+'score.py':'Входы, преобразование показаний гироскопа и расчёт PSNR для авторских моделей',
    run+'summarize_csv.py':'Пересчёт парных результатов по CSV без весов моделей',
    run+'render_figure.py':'Воспроизведение четырёх вариантов одного кадра',
    run+'figure.json':'Кадр 49. Выбор участка, покадровые значения и SHA-256 изображений',
    forecast+'family-effects.csv':'Прогноз смаза. Парные эффекты по 18 независимым семействам',
    forecast+'results.json':'Прогноз смаза при IMU 200 Гц. Первичная метрика и дополнительные контроли',
    dynamics+'family-results.csv':'Прогноз по модели поворота первого порядка. Результаты всех 18 семейств',
    'north-star-preview-shape-confirm-v1/results.json':'Исходный опыт на 54 кадрах. Геометрия и восьмиточечная коррекция',
    'trajectory-wiener-cnn-v1/evidence.json':'Сверка восстановителей по независимым маршрутам, включая обычную ходьбу',
    base+'comparisons.json':'Отдельный тест на 48 стартах. Опубликованные модели, режимы затвора, сценарии и парные интервалы',
}
for path,title in titles.items():
    key=prefix+path
    if key in old: continue
    f=root/key if path!=run+'figure.json' else work/'figure.json'
    data=f.read_bytes()
    payload['docs'].append([key,title,'Данные к трём страницам','Код' if path.endswith('.py') else 'Первичные результаты / протокол',
                            data.decode('utf-8'),hashlib.sha256(data).hexdigest()])
payload['series'].append([run.rstrip('/'),prefix+run+'protocol.json','Парное сравнение с авторскими моделями на тех же 54 кадрах',prefix+run+'result.json'])
payload['digest'].append(['Прямое сравнение на 54 кадрах', 'Абсолютный PSNR, парная разность с калиброванным SharpStep и чувствительность к шкале яркости.',prefix+run+'result.json'])
payload['gloss'].append(['SharpStep с локальным фильтром Винера', 'Пять поз дают следы смещения по участкам. Свёрточная сеть уточняет результат локальной деконволюции. После калибровки модель выбирает долю этой поправки по данным участка.',prefix+'trajectory-wiener-cnn-v1/README.md'])
docs = {r[0] for r in payload['docs']}
def ref(p,label):
    key=prefix+p
    assert key in docs, key
    return '<a href="#item='+quote(key,safe='/')+'">'+label+'</a>'
def a(url,title):
    return '<a href="'+html.escape(url,quote=True)+'">'+title+'</a>'
deep=a('https://github.com/jannemus/DeepGyro','код и веса Mustaniemi и соавт.')
jcd=a('https://openaccess.thecvf.com/content/CVPR2021/html/Zhong_Towards_Rolling_Shutter_Correction_and_Deblurring_in_Dynamic_Scenes_CVPR_2021_paper.html','Zhong, Zheng и Sato, CVPR 2021')
gd=a('https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Gyro-based_Neural_Single_Image_Deblurring_CVPR_2025_paper.html','Yang и соавт., CVPR 2025')
gDVD=a('https://cg.postech.ac.kr/researches/GyroDVD/','Rim и соавт., GyroDVD')
gamd=a('https://arxiv.org/abs/2402.06854','Luan и соавт., GAMD')
kimu=a('https://doi.org/10.1177/0278364914557968','Kim и Ueda, IJRR 2015')
pat=a('https://patents.google.com/patent/US11472036B2/en#claims','US11472036B2, пункты 1 и 10')
senso=a('https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-ipr.2018.6678','Gültekin и Saranlı, IET Image Processing 2019')
d=json.loads((root/(prefix+base+'comparisons.json')).read_bytes())
number=lambda x:f'{x:.3f}'.replace('.',',')
old_methods=[('Входной кадр','raw'),('SharpStep, датчики','sharpstep_sparse_sensors'),('SharpStep, те же датчики и обе команды','sharpstep_sparse_both'),('DeepBlind, авторские веса','deepblind'),('DeepGyro, авторские веса','deepgyro_sparse'),('DeepGyro-Go2, дообучен проектом','deepgyro_adapted_sparse'),('JCD, авторские веса BS-RSCD','jcd')]
table_rows=''.join('<tr><td>'+label+'</td>'+''.join('<td>'+number(d['conditions'][cond]['all']['mean'][key]['psnr_db'])+'</td>' for cond in ['blur_only','combined'])+'</tr>' for label,key in old_methods)
section=f'''<section id="report"><h2>Проверка результатов отчёта</h2>
<p>Прямой опыт включает девять стартов, три исполненных направления поворота на старт и две ранние экспозиции на направление. Каждому старту присвоен одинаковый вес. Полный RGB сравнивался с резким изображением в центре экспозиции. Свет соответствует 1 000 электронам в белом за 8 мс, шум считывания — 3 электрона. Для исходного кадра, обоих вариантов с командой и без неё и опубликованных соперников использованы одни и те же 54 пары изображений.</p>
<p>{ref(run+'scores.csv','54 строки и хеши входов')} · {ref(run+'result.json','Средние и интервалы')} · {ref(run+'protocol.json','Состав данных, доступность IMU и хеши весов')} · {ref(run+'summarize_csv.py','Независимый пересчёт таблицы по CSV')} · {ref(run+'score.py','Расчёт выходов авторских сетей')}</p>
<p>В CSV <code>sensor</code> и <code>command_sensor</code> задают две версии при полной коррекции. Префикс <code>cal_</code> означает подбор силы поправки, <code>cal_blind</code> — отдельно обученный вариант только по RGB. Столбцы DeepBlind и DeepGyro рассчитаны в общей шкале с обрезанием диапазона до [0, 1] и округлением к 8 битам. Суффикс <code>_png</code> означает дополнительную обработку яркости каждого снимка, принятую в скрипте сохранения авторов. После просмотра оценок основного режима её проверили отдельно. Для DeepGyro доступны гироскопические пакеты к закрытию затвора. Для SharpStep взят предэкспозиционный прогноз. Приведённые баллы характеризуют качество на Go2 при этих схемах ввода. {deep}</p>
<p>Сенсорный прогноз строится по инерциальным измерениям, углам и скоростям суставов и контактам. Для варианта с планом к тем же пяти позам прибавляется заранее обученная поправка по разности требуемой скорости поворота и последнего полученного показания гироскопа. При восстановлении участок проецируется на рабочую плоскость глубиной 1,5 м. Фильтр Винера и четырёхслойная остаточная сеть обрабатывают один RGB-кадр. Выход после калибровки — смесь этого результата и локального фильтра фотонного шума. Силу поправки по участку регрессор учил на отдельных маршрутах 41–50, после просмотра первых тестовых результатов. {ref('trajectory-wiener-cnn-v1/README.md','Архитектура и обучение')} · {ref('trajectory-wiener-cnn-v1/FOLLOWUP.md','Протокол калибровки')} · {ref('trajectory-wiener-cnn-v1/evidence.json','Полные парные оценки')}</p>
<p>На рисунке показаны исходный кадр <code>psf-confirm-01-reverse</code>, индекс 49, два восстановленных результата и независимый резкий рендер в середине экспозиции. Первое семейство, ветвь разворота и второй кадр выбраны по порядку в эксперименте. Фрагмент 104 × 64 в позиции (240, 8) выбран по энергии градиента сглаженного входного изображения. PSNR рассчитан по всему кадру. {ref(run+'figure.json','Значения PSNR, выбор участка и хеши всех четырёх панелей')} · {ref(run+'render_figure.py','Воспроизведение панелей')}</p>
<h3>Прогноз и качество RGB</h3>
<p>В первой серии на 54 кадрах с IMU 10 Гц команда снизила ошибку траектории оптического следа с 0,5785 до 0,4746 пикселя при ширине изображения 192 пикселя. Они же использованы для таблиц PSNR. В отдельной заранее зарегистрированной серии на 108 экспозициях (18 новых стартов, IMU 200 Гц) среднее снижение составило 0,11645 пикселя относительно 0,41865 без плана, или 27,8%. Метрика оценивает форму пространственного следа с оптимальным сопоставлением положений. Из неё нельзя вычислить PSNR. На первом окне интервал для дополнительной пользы плана включал ноль. На втором окне план помогал сильнее. К закрытию затвора разность вновь мала. {ref('north-star-preview-shape-confirm-v1/results.json','54 кадра и общий геометрический оператор')} · {ref(forecast+'results.json','108 экспозиций и фазы манёвра')} · {ref(forecast+'family-effects.csv','18 независимых стартов')} · {ref(dynamics+'family-results.csv','Сравнение с моделью поворота первого порядка')}</p>
<h3>Отдельное сравнение опубликованных алгоритмов на 48 стартах</h3>
<p>Для каждого режима использованы одни и те же 1 344 кадра из 48 стартов, 384 × 216, 30 кадр/с, IMU 10 Гц с задержкой 20 мс. Сравнение идёт на общей внутренней области с отступом 8 пикселей от краёв. В правом столбце к смазу за 20 мс добавлено построчное считывание длительностью 10 мс. Обе версии SharpStep используют прежний трёхкадровый восстановитель и один набор его весов. Для доверительных интервалов этой серии применяли стратифицированный бутстрэп по целым стартам (4 999 повторов).</p>
<table class="cohort"><thead><tr><th>Метод</th><th>Глобальный затвор, PSNR, дБ</th><th>Смаз и построчное считывание, PSNR, дБ</th></tr></thead><tbody>{table_rows}</tbody></table>
<p>По всем кадрам с глобальным затвором добавление обеих команд к тем же датчикам изменило PSNR на −0,0076 дБ [−0,0215…+0,0006]. Для построчного считывания и смаза разность +0,0543 дБ [−0,0747…+0,1652]. На 384 кадрах ускорения этих же 48 стартов соответствующие разности −0,0002 дБ [−0,0091…+0,0077] и +0,5032 дБ [+0,3033…+0,7134]. JCD решает совместную коррекцию построчного считывания и смаза по соседним RGB и в этом тесте использует следующий кадр. Прямое сравнение с глобальным затвором включает перенос за пределы её исходной задачи. {ref(base+'comparisons.json','Все результаты и адаптация ввода')} · {jcd}</p>
<h3>Что объясняет ограничения метода</h3>
<ul>
<li>В тесте архитектуры на 39 кадрах с сильным движением новая сеть выиграла у прежней на +1,609 дБ при одинаковой истинной траектории. Для одной новой сети с одинаковыми весами истинная траектория дала +1,626 дБ сверх нулевой. В отдельном сравнении усиленный отбор быстрых движений при обучении дал +0,075 дБ на этой подгруппе и −0,185 дБ на всей выборке. {ref('trajectory-wiener-cnn-v1/README.md','Порог движения, четыре схемы обучения и тесты')}</li>
<li>При быстрой одометрии к закрытию затвора на 44 полных новых маршрутах вариант с датчиками и командами дал +0,0406 дБ к сети только по RGB (95% ДИ от +0,0115 до +0,0696) и −0,5422 дБ к DeepGyro с тем же быстрым гироскопом. В этом сравнении сразу меняются доступ к одометрии и команде. {ref('sharpstep-campaign-20261128/fast-noisy-confirm/README.md','Независимый опыт с быстрой IMU')}</li>
<li>В четырёхкадровой реконструкции сырых Bayer-данных на 45 новых мирах замена визуальной оценки движения гироскопом и командой скорости дала +0,0066 дБ, а точное движение и глубина дали +0,0128 дБ к той же визуальной оценке. Даже точное движение даёт разный резерв в разных восстановителях. {ref('sharpstep-campaign-20261130/raw-exposure-inverse/README.md','RAW, известные позы и глубина')}</li>
<li>На 36 новых семействах со скрытой отменой манёвра ошибка будущей проекции выросла при добавлении уже доставленного плана. Парные записи на физических ANYmal и Go2-W дают измерения поз и точек, полного синхронного резкого RGB-эталона в этих сериях нет. {ref('sharpstep-campaign-20261130/twist-transfer/README.md','Фактическое и отменённое действие')} · {ref('sharpstep-campaign-20261130/physical-twist-forecast/README.md','Прогноз на физических миссиях')} · {ref('sharpstep-campaign-20261128/physical-restoration/README.md','Физические стереопары')}</li>
</ul>
<h3>Приоритет и методы из постановки проекта</h3>
<p>Kim и Ueda (2015) оценивали ядро смаза по входным переключающим командам и динамике реального одноосевого привода камеры. Berg и Beardsworth описали в патенте предварительный расчёт ядра по плану робота и его обновление по телеметрии. У SensoRHex опубликована двухкадровая инерциальная коррекция на шагающей платформе. Количественные сравнения между их публикациями и SharpStep требуют общего стенда. {kimu} · {pat} · {senso}</p>
<p>В исходном обзоре SharpStep указаны гироскопические DeepGyro и GAMD, сеть JCD, выбор времени экспозиции (Mutlu), коррекция построчного считывания (Mo) и видеостабилизация (Shi). В таблицах этого отчёта авторские модели DeepBlind, DeepGyro и JCD измерены на данных проекта. GAMD использует карты смаза из IMU. Более поздние GyroDeblurNet для одного изображения и GyroDVD для видео представляют ещё два подхода с гироскопом. Сопоставимые баллы этих трёх моделей на 54 кадрах здесь отсутствуют. {gamd} · {gd} · {gDVD} · {ref('sharpstep-campaign-20261128/modern-baseline/README.md','Условия ввода GyroDeblurNet')} · {ref('north-star-source-ledger-v1/README.md','История постановки')}</p>
</section>'''
pref = src[:m.start()]
pref=pref.replace('<nav>', '<nav><a href="#report">Данные к отчёту</a>',1)
pref=pref.replace('Путь указан от корня ZIP с исследовательскими данными.', 'Пути приведены от корня проекта. Каталог охватывает историю работ. Список файлов компактного ZIP приведён в его SHA256SUMS.')
assert '<section id="route">' in pref
pref=pref.replace('<section id="route">',section+'<section id="route">',1)
pref=pref.replace('</style>','.cohort{width:100%;border-collapse:collapse;font-size:.95em}.cohort th,.cohort td{padding:.35rem .55rem;border-bottom:1px solid #c8d6d3;text-align:right}.cohort td:first-child,.cohort th:first-child{text-align:left}.cohort thead{background:#e5efeb}</style>',1)
jsdata=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
out=pref+m.group(1)+jsdata+src[m.end(2):]
(work/'experiments.html').write_text(out)
merged=json.loads(re.search(r'id="payload"[^>]*>(.*?)</script>',out,re.S)[1])
assert all(old[row[0]] == row for row in merged['docs'] if row[0] in old)
assert len(merged['docs'])==len({r[0] for r in merged['docs']})
print('total docs',len(merged['docs']),'series',len(merged['series']),'bytes',len(out.encode()),'old docs intact',len(old))
