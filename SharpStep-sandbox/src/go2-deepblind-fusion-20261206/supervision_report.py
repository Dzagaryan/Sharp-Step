"""RGB effects of targeted supervision, plus the registered independent test of the conditioned generator."""
from pathlib import Path
import numpy as np
from data import read
from study_data import HERE
from shutter_visibility import rows


def supervision(sheet,tab,num,ci):
    root=HERE/'coefficient-teacher'
    basic=root/'validation-gains.csv'
    if not basic.is_file():return
    values={(r['program'],r['before'],r['after']):r for r in rows(basic)}
    eq=root/'equivalent/validation-gains.csv'
    if eq.is_file():values.update({('equivalent_teacher',r['before'],r['after']):r for r in rows(eq)})
    table=[]
    for mode,name in [('direct_mse','Только ошибка восстановленного RGB'),('aligned_teacher','Подсказка по резкому цвету в этом пикселе'),
                      ('shifted_teacher','Та же подсказка, сдвинутая внутри кадра'),('equivalent_teacher','Любая из подсказок, дающих тот же цвет')]:
        both=values.get((mode,'rgb','full'))
        if both:table.append([name,num(float(both['mse_base']),3),num(float(both['mse_new']),3),ci(both),ci(values[mode,'path_sensors','full'])])
    if not table:return
    body=('<p>Один DeepBlind с четырьмя вариантами поправки к цвету. Строки меняют цель обучения селектора, его слои и число параметров одинаковы. '
          'Полный прямой вход — картинка + прогноз траектории камеры по датчикам + команды + сырые датчики. Выход — целый RGB8. '
          'Подсказку вычисляли по резкому эталону только при обучении. Сравнение на 1155 сильных валидационных кадрах, шесть семейств, один старт.</p>'+
          tab(['Как обучался селектор','MSE при входе «картинка»','MSE при полном входе','Снижение MSE полного входа сверх картинки [95% ДИ]',
               'Команды сверх картинки + траектории камеры + датчиков [95% ДИ]'],table))
    contrast=root/'paired-input-interaction.csv'
    if contrast.is_file():
        c=next(r for r in rows(contrast) if r['base']=='direct_mse')
        change=float(c['difference_pp'])
        verb='уменьшила' if change<0 else 'увеличила'
        body+='<p>Подсказка для своего пикселя '+verb+' выигрыш от дополнительных входов на '+num(abs(change),3)+' п. п. относительно обычного обучения. Парная разность составила '+num(change,3)+' п. п. ['+num(float(c['low_pp']),3)+'; '+num(float(c['high_pp']),3)+'].</p>'
    audit=root/'identifiability/summary.json'
    if audit.is_file():
        a=read(audit);pct=a['within_family_rates_then_equal_mean']['exact_all']
        body+=('<p>Почему проверялись несколько подсказок одного цвета? На '+format(a['measured_pixels'],',').replace(',',' ')+' учебных пикселях у '+
               num(pct,1)+'% нашлись существенно разные коэффициенты, дающие побитно одинаковый RGB8. '
               'Метод переноса дополнительной учебной информации описан у <a href="https://leon.bottou.org/publications/pdf/iclr-2016.pdf">Lopez-Paz и соавторов (ICLR 2016)</a>.</p>')
    sheet('Помогает ли подсказывать сети локальную поправку во время обучения?',body)


def independent(sheet,tab,num,ci,label):
    root=HERE/'conditioned-candidates/independent'
    if not (root/'gains.csv').is_file():return
    design=read(root/'freeze.json');gains=rows(root/'gains.csv')
    records={r['arm']:r for r in rows(root/'metrics.csv') if r['group']=='strong'}
    by={(r['before'],r['after']):r for r in gains if r['group']=='strong'}
    arms={'rgb':'Картинка','path':'Картинка + траектория камеры','path_commands':'Картинка + траектория камеры + команды',
          'path_sensors':'Картинка + траектория камеры + сырые датчики','full':'Картинка + траектория камеры + команды + сырые датчики'}
    compare_tag='selected_rgb' if 'selected_rgb' in records else 'rgb'
    primary=by[compare_tag,'full']
    table=[]
    seeds=read(HERE/'conditioned-candidates/repetition/weights.json')['seeds']
    for tag in [*arms,'selected_rgb']:
        if tag not in records:continue
        row=records[tag]
        if tag=='selected_rgb' and design['rgb']==design['core']:
            p=[read(HERE/'round3/prospective-3'/f'{design["core"]}-rgb-{s}'/'profile.json') for s in seeds]
        else:
            p=[next(r for r in rows(root/str(s)/'profile.csv') if r['arm']==tag) for s in seeds]
        names={'pixel_bounded':'Попиксельная ограниченная поправка','pixel_signed':'Попиксельная знаковая поправка'}
        name=(names.get(design['rgb']) or label(design['rgb'])) if tag=='selected_rgb' else 'Генератор резких деталей'
        table.append([name,arms.get(tag,'Картинка'),num(float(row['mse']),3),num(float(row['psnr']),3),num(float(row['ssim']),4),
                      num(int(p[0]['parameters'])/1e6,3),num(float(np.median([float(x['ms']) for x in p])),1)])
    body=('<p>Третья независимая выборка. Все '+primary['frames']+' сильных кадров, '+primary['routes']+' маршрутов, '+primary['families']+
          ' семейств, три обучения. Каждая строка восстанавливает целый RGB8. Во всех строках с траекторией камера движется по одному прогнозу из датчиков. '
          'Время GPU включает обработку изображения от RGB-входа до окончательного кадра при готовых сигналах.</p>'+
          tab(['Надстройка DeepBlind','Прямой вход деблюрера','MSE ↓','PSNR, дБ ↑','SSIM ↑','Млн параметров','мс'],table)+
          '<p>Снижение ошибки полного входа сверх выбранной по валидации RGB-базы '+ci(primary)+'. '
          'В одной архитектуре добавление траектории дало '+ci(by['rgb','path'])+', команд поверх траектории '+ci(by['path','path_commands'])+
          ', сырых датчиков поверх траектории и команд '+ci(by['path_commands','full'])+
          '. При уже доступных траектории и датчиках выигрыш от команды составил '+ci(by['path_sensors','full'])+'.</p>')
    sheet('Переносится ли польза генератора деталей на независимые маршруты?',body)
    images=root/'examples'
    meta=read(images/'coordinates.json')
    names=[('Смазанная картинка','input'),('Резкий эталон','sharp'),*((s,t) for t,s in arms.items())]
    if compare_tag=='selected_rgb':names.append(('Выбранный по валидации RGB-деблюрер','selected_rgb'))
    grid='<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px">'
    for name,file in names:
        image=images/(file+'.png')
        if not image.is_file():raise ValueError(('Missing matching example',image))
        grid+='<div><b style="font-size:12px">'+name+'</b><div style="width:185px;height:118px;overflow:hidden"><img style="width:384px;max-width:none;transform:translate(-100px,-48px)" src="'+image.as_uri()+'"></div></div>'
    sheet('Как генератор деталей восстановил один и тот же участок?', '<p>Первый по имени маршрут и номер сильного кадра. Маршрут '+meta['route']+', кадр '+str(meta['frame'])+
          ', участок от (100, 48), размер 185 × 118. Первый заранее выбранный старт.</p>'+grid+'</div>')


def latent_views(sheet,tab,num,ci):
    root=HERE/'latent-exposure'
    file=root/'validation-gains.csv'
    if not file.is_file():return
    values={(r['program'],r['output'],r['before'],r['after']):r for r in rows(file)}
    table=[]
    for mode,name in [('center_only','Только середина выдержки'),('time_ordered','Середина, начало и конец в правильном порядке'),
                      ('order_free','Середина, начало и конец в любом из двух порядков')]:
        core=values.get((mode,'center','rgb','full'))
        if core:table.append([name,num(float(core['mse_base']),3),num(float(core['mse_new']),3),ci(core),
                              ci(values[mode,'endpoints','rgb','full']),ci(values[mode,'center','path_sensors','full'])])
    if not table:return
    body=('<p>Все три программы обучения используют одинаковый DeepBlind. Рабочий выход — резкий кадр целиком в середине выдержки. '
          'Полный прямой вход — одна картинка + прогноз траектории камеры по датчикам + команды + сырые датчики. '
          'При обучении сеть также могла видеть в качестве целевых изображений два резких вида, разделённых 19,58 мс. '
          'При применении оба вида модель строит сама. 1155 сильных кадров шести разработочных семейств, один старт.</p>'+
          tab(['Какие моменты служат учебной целью','MSE центра, картинка','MSE центра, полный вход','Прибавка полного входа, центр [95% ДИ]',
               'Прибавка полного входа, два боковых вида [95% ДИ]','Команды сверх датчиков и траектории, центр [95% ДИ]'],table))
    paired=root/'paired-input-interaction.csv'
    if paired.is_file():
        c=next(r for r in rows(paired) if r['base']=='center_only' and r['new']=='time_ordered')
        body+='<p>Обучение с правильным порядком боковых видов изменило пользу сигналов для центральной MSE на '+num(float(c['difference_pp']),3)+' п. п. ['+num(float(c['low_pp']),3)+'; '+num(float(c['high_pp']),3)+'].</p>'
        compare_order=next((r for r in rows(paired) if r['base']=='order_free' and r['new']=='time_ordered'),None)
        if compare_order:
            body+='<p>При обучении по одним и тем же крайним видам требование правильного порядка изменило прибавку полного входа на '+num(float(compare_order['difference_pp']),3)+' п. п. ['+num(float(compare_order['low_pp']),3)+'; '+num(float(compare_order['high_pp']),3)+'].</p>'
    from latent_objective_effect import build as center_comparison
    absolute=center_comparison()
    if absolute:
        change=next(r for r in absolute if (r['base'],r['new'],r['arm'])==('center_only','time_ordered','full'))
        body+='<p>При одинаковом полном входе замена учебной цели «центр» на «центр и два крайних вида в правильном порядке» дала снижение MSE центральной картинки '+ci(change)+'.</p>'
    order=root/'path-order/gains.csv'
    if order.is_file():
        by_key={(r['program'],r['arm'],r['output']):r for r in rows(order)}
        selected=next((mode for mode in ('time_ordered','center_only') if (mode,'full','center') in by_key),None)
        if selected:
            title='с подсказкой правильного порядка' if selected=='time_ordered' else 'с обучением только по центру'
            body+=('<p>На одних весах модели '+title+' во всех 1155 кадрах развернули только входную траекторию. '
                   'При полном входе снижение MSE за счёт правильного порядка составило для центра '+ci(by_key[selected,'full','center'])+
                   ', для начала и конца с учётом времени — '+ci(by_key[selected,'full','ends'])+
                   '. При оценке пары в лучшем из двух порядков эффект составил '+ci(by_key[selected,'full','unordered_ends'])+'.</p>')
    body+='<p>Эксперимент адаптирует восстановление последовательности из одной экспозиции по работе <a href="https://openaccess.thecvf.com/content_cvpr_2018/papers/Jin_Learning_to_Extract_CVPR_2018_paper.pdf">Jin и соавторов (CVPR 2018)</a>.</p>'
    sheet('Помогает ли восстановление начала и конца выдержки улучшить главный кадр?',body)


def photometric(sheet,tab,num,ci):
    root=HERE/'photometric-integral'
    scores=root/'validation-gains.csv'
    if not scores.is_file():return
    by={(r['program'],r['before'],r['after']):r for r in rows(scores)}
    results=[]
    for mode,name in [('center_ratio','Резкий центральный кадр'),('supervised_ratio','Центр и изменения яркости внутри выдержки')]:
        both=by.get((mode,'rgb','full'))
        if both:
            results.append([name,num(float(both['mse_base']),3),num(float(both['mse_new']),3),ci(both),
                            ci(by[mode,'path','path_commands']),ci(by[mode,'path_sensors','full'])])
    if not results:return
    body=('<p>Надстройка DeepBlind оценивает изменения яркости в пяти положениях затвора. По этим изменениям '
          'она переводит средний цвет за выдержку в оценку цвета в середине. Полный прямой вход — картинка + '
          'траектория камеры по датчикам + команды + сырые датчики. Выход — целый центральный резкий RGB. '
          '1155 сильных кадров, 12 маршрутов и шесть разработочных семейств, первый старт.</p>'+
          tab(['Учебный эталон','MSE, только картинка','MSE, полный вход','Полный вход сверх картинки [95% ДИ]',
               'Команды сверх картинки и траектории [95% ДИ]','Команды сверх картинки, траектории и датчиков [95% ДИ]'],results))
    contrast=root/'objective-interaction.json'
    if contrast.is_file():
        r=read(contrast)
        body+='<p>Обучение по изменениям яркости изменило выигрыш полного набора входов на '+num(r['difference_pp'],3)+' п. п. ['+num(r['low'],3)+'; '+num(r['high'],3)+'].</p>'
    auxiliary=root/'radiometry/comparisons.csv'
    if auxiliary.is_file():
        by_metric={r['before']:r for r in rows(auxiliary) if r['arm']=='full'}
        if 'center_ratio_log_mse' in by_metric and 'center_ratio_rgb_mse' in by_metric:
            body+=('<p>При одинаковом полном входе обучение по яркости начала и конца выдержки снизило MSE прогноза '
                   'логарифмического изменения яркости на '+ci(by_metric['center_ratio_log_mse'])+
                   '. Для резкого центрального RGB снижение составило '+ci(by_metric['center_ratio_rgb_mse'])+
                   '. Прогноз изменения света стал точнее, а ошибка готового изображения выросла.</p>')
    oracle=root/'privileged-radiometry/gains.csv'
    if oracle.is_file():
        by_pair={(r['before'],r['after']):r for r in rows(oracle) if r['program']=='center_ratio'}
        five=by_pair['native','true5_gate']
        all_samples=by_pair['native','true48_gate']
        body+=('<p>В диагностике с теми же весами коэффициент смешивания зафиксирован. При подстановке истинного отношения яркостей '
               'по пяти резким видам MSE изменилась с '+num(float(five['mse_base']),3)+' до '+num(float(five['mse_new']),3)+
               ' ('+ci(five)+'). По всем 48 отсчётам MSE составила '+num(float(all_samples['mse_new']),3)+
               '. Для получения этих отношений использован неизвестный роботу резкий эталон каждого пикселя.</p>')
    body+=('<p>Прообраз метода использовал оптические события и один кадр. На синтетических данных GoPro '
           'Pan и соавторы получили 29,06 дБ и SSIM 0,9430, RGB-метод Tao — 30,26 дБ и 0,9342. '
           'В нашем опыте изменения яркости оцениваются по данным Go2. '
           '<a href="https://openaccess.thecvf.com/content_CVPR_2019/html/Pan_Bringing_a_Blurry_Frame_Alive_at_High_Frame-Rate_With_an_CVPR_2019_paper.html">Pan и соавторы, CVPR 2019, таблица 1</a>.</p>')
    sheet('Помогает ли световой контраст за выдержку восстановить середину кадра?',body)

def balanced_training_section(sheet,tab,num,ci):
    root=HERE/'balanced-development'
    path=root/'training-comparison/gains.csv'
    if not path.is_file():
        return
    table=[]
    gains=rows(path)
    population=rows(root/'population.csv')
    n=sum(int(r['strong']) for r in population if r['role']=='validation')
    for split,label in [('flat','Шесть семейств на ровной поверхности, 1155 сильных кадров'),
                        ('all_three_terrains','Шесть новых семейств на трёх поверхностях, '+str(n)+' сильных кадров')]:
        for before,training in [('previous','Прежние 12 семейств на двух рельефах'),('balanced','Новые 12 семейств на трёх рельефах')]:
            by={(r['before'],r['after']):r for r in gains if r['validation']==split and r['training_before']==before==r['training_after']}
            both=by['rgb','full']
            table.append([label,training,num(float(both['mse_base']),3),num(float(both['mse_new']),3),ci(both),ci(by['path_sensors','full'])])
    body=('<p>Одна надстройка DeepBlind разлагает поправки датчиков и команд по отдельным направлениям. '
          'Версия только по картинке и полная версия обучены на одинаковых маршрутах. Полный прямой вход — картинка + '
          'траектория камеры по датчикам + команды + сырые датчики. Выход — центральный резкий RGB целиком после закрытия затвора. '
          'Для каждого набора используются все сильные кадры. Один старт, 1600 шагов и одинаковая RGB-основа.</p>'+
          tab(['Где оценивали','На чём обучали','MSE, картинка','MSE, полный вход','Все сигналы сверх картинки [95% ДИ]',
               'Команды сверх картинки, траектории и датчиков [95% ДИ]'],table))
    delta=next(r for r in gains if r['validation']=='all_three_terrains' and r['training_before']=='previous' and r['training_after']=='balanced' and r['after']=='full')
    body+='<p>При неизменном полном входе замена учебных маршрутов дала снижение MSE '+ci(delta)+' на новой валидации. Вместе с рельефами изменились и учебные сцены.</p>'
    sheet('Изменился ли вклад сигналов после обучения на трёх рельефах?',body)

def integrated_section(sheet,tab,num,ci):
    root=HERE/'integrated-radiometry'
    path=root/'validation-gains.csv'
    if not path.is_file():
        return
    by={(r['program'],r['before'],r['after']):r for r in rows(path)}
    table=[]
    for p,label in [('central_integral','Резкий RGB'),('aligned_integral','Резкий RGB и попиксельная средняя яркость'),
                    ('displaced_integral','Резкий RGB и та же подсказка со сдвигом')]:
        both=by.get((p,'rgb','full'))
        if both:
            table.append([label,num(float(both['mse_base']),3),num(float(both['mse_new']),3),ci(both),
                          ci(by[p,'path_sensors','full'])])
    body=('<p>Надстройка DeepBlind предсказывает по доступным данным одно отношение средней яркости за выдержку к яркости '
          'центрального вида. Полный прямой вход — картинка + траектория камеры по датчикам + команды + сырые датчики. '
          'Выход — целый центральный резкий кадр. Подсказка вычислена по 48 моментам экспозиции только при обучении. '
          '1155 сильных кадров, 12 маршрутов, шесть семейств, один старт.</p>'+
          tab(['Цель обучения','MSE, картинка','MSE, полный вход','Все сигналы сверх картинки [95% ДИ]','Команды сверх картинки, траектории и датчиков [95% ДИ]'],table))
    contrasts=root/'interaction.csv'
    if contrasts.is_file():
        c=next((r for r in rows(contrasts) if r['before']=='central_integral' and r['after']=='aligned_integral'),None)
        if c:
            body+='<p>Обучение с попиксельной подсказкой изменило пользу сигналов на '+num(float(c['diff_pp']),3)+' п. п. ['+num(float(c['low_pp']),3)+'; '+num(float(c['high_pp']),3)+'].</p>'
    sheet('Помогает ли предсказание средней яркости за выдержку использовать данные робота?',body)

def confidence_bound(sheet,tab,num,ci):
    root=HERE/'photometric-integral/gate-diagnostic'
    if not (root/'gains.csv').is_file():
        return
    by={(r['program'],r['before'],r['after']):r for r in rows(root/'gains.csv')}
    tabrows=[]
    for p,label in [('center_ratio','Обучение по центральному RGB'),('supervised_ratio','Обучение по центральному RGB и крайним яркостям')]:
        start=by[p,'native','known_frame']
        tabrows.append([label,num(float(start['mse_base']),3),ci(start),ci(by[p,'native','known_tile']),
                        ci(by[p,'native','known_pixel_unsigned']),ci(by[p,'native','known_pixel_signed'])])
    body=('<p>На 1155 сильных кадрах из 12 маршрутов и шести валидационных семейств зафиксированы рабочие фотометрические '
          'кандидаты DeepBlind. Входы — картинка + траектория камеры по датчикам + команды + сырые датчики. '
          'Для диагностики резкий эталон используется только при выборе коэффициента поправки. Один коэффициент применяется к трём каналам цвета. '
          'Выход — целый центральный RGB. В ячейках указано снижение его MSE относительно рабочего попиксельного коэффициента сети.</p>'+
          tab(['Как обучали модель','MSE рабочего варианта','Эталон, один вес на кадр [95% ДИ]','Эталон, вес на 8×8 [95% ДИ]',
               'Эталон, пиксельный вес от 0 до 1 [95% ДИ]','Эталон, пиксельный вес от −1 до 1 [95% ДИ]'],tabrows)+
          '<p>Знаковая поправка по каждому пикселю дала наибольшее снижение MSE, когда вес подсказывал резкий эталон. '
          'Эта величина измеряет возможности выбора из имеющихся поправок. Рабочий выбор проверяется отдельно с информацией, доступной к закрытию затвора.</p>')
    controls=root.parent/'direction-controls/gains.csv'
    if controls.is_file():
        experiments={(r['before'],r['after']):r for r in rows(controls)}
        plain=experiments['anchor','image_difference_oracle']
        gray=experiments['anchor','gray_difference_oracle']
        right=experiments['rgb_model_oracle','aligned_oracle']
        donor=experiments['foreign_packet_oracle','aligned_oracle']
        command=experiments['foreign_commands_working','aligned_working']
        body+=('<p>Если эталон выбирает коэффициент, то даже поправка от RGB-основы к смазанной картинке даёт '
               +ci(plain)+' относительно основы. Одинаковая поправка во всех трёх цветовых каналах, с амплитудой из картинки и весом из эталона, дала '+ci(gray)+'. При той же подсказке смена обученной RGB-модели на полную дала '
               +ci(right)+', а замена чужого пакета движения на правильный при тех же весах дала '+ci(donor)
               +'. С рабочим коэффициентом замена только чужих команд на правильные дала '+ci(command)+'.</p>')
    real=HERE/'signed-confidence/validation-gains.csv'
    if real.is_file():
        v=[r for r in rows(real) if r['before']=='rgb' and r['after']=='full' and r['before_program']==r['after_program']]
        names={'signed_rgb_loss':'обучение по RGB','signed_aligned_target':'с попиксельной подсказкой','signed_shifted_target':'со сдвинутой подсказкой'}
        body+='<p>При рабочем выборе коэффициента дополнительный эффект полного входа сверх картинки составил '+', '.join(names[r['after_program']]+' '+ci(r) for r in v)+'.</p>'
    learned=HERE/'luminance-gain/validation-gains.csv'
    if learned.is_file():
        by_pair={(r['before'],r['after']):r for r in rows(learned)}
        joint=by_pair['rgb','full']
        body+=('<p>У рабочей надстройки, обученной выбирать ахроматическую поправку, MSE с картинкой составила '
               +num(float(joint['mse_base']),3)+', с картинкой + траекторией камеры + командами + датчиками — '
               +num(float(joint['mse_new']),3)+'. Выигрыш полного входа '+ci(joint)+'.</p>')
    groups=HERE/'luminance-gain/event-contrasts.csv'
    if groups.is_file():
        group=next(r for r in rows(groups) if r['group']=='cmd_response')
        body+=('<p>На '+group['frames']+' кадрах смены команды с откликом камеры рабочая поправка дала '
               +ci(group)+' от добавления команд к картинке и траектории. ДИ рассчитан по '+group['families']+' семействам.</p>')
    sheet('Насколько важен локальный выбор знака фотометрической поправки?',body)

def fourth_rare_section(sheet,tab,num,ci,label):
    root=HERE/'fourth-returns'
    if not (root/'gains.csv').is_file():
        return
    selected=read(HERE/'round4/freeze.json')['selected']['full']
    measured={(r['group'],r['comparison']):r for r in rows(root/'gains.csv') if r['arch']==selected}
    pop={r['group']:r for r in rows(root/'coverage.csv')}
    groups=[('all','Обе группы'),('maneuver_pool','Все шаблоны манёвров'),('return_enriched','Шаблоны с возвратами на разработке')]
    table=[]
    for group,desc in groups:
        r=pop[group]
        vals=[ci(measured[group,k]) if (group,k) in measured else 'Нет кадров' for k in ('all_vs_best_rgb','trajectory','commands_after_trajectory','sensors_after_commands')]
        table.append([desc,r['families_recorded'],r['event_families'],r['event_routes'],r['event_frames'],*vals])
    body=('<p>Дополнительная независимая проверка четвёртой серии. DeepBlind с надстройкой «'+label(selected)+
          '», три старта. Кадр включён, если длина следа не меньше 4,37 px и конечное смещение не больше половины длины пути. '
          'Фазу камеры выбрали до восстановления по геометрии, одну для обеих ветвей каждой семьи. '
          'Траектория во всех основных вариантах предсказана только по датчикам. Выход — целый резкий RGB.</p>'+
          tab(['Манёвры','Семейств исследовано','Семейств с кадрами','Маршрутов с кадрами','Кадров','Полный вход сверх сильнейшей картинки [95% ДИ]',
               'Траектория сверх картинки [95% ДИ]','Команды сверх картинки и траектории [95% ДИ]','Датчики сверх картинки, траектории и команд [95% ДИ]'],table))
    if ('all','trajectory') in measured:
        body+=('<p>На всех найденных возвратах добавление траектории к картинке дало '+ci(measured['all','trajectory'])+
               '. Эти оценки относятся к отобранным кадрам возврата.</p>')
    sheet('Что даёт траектория, когда камера возвращается почти в исходную позу?',body)
