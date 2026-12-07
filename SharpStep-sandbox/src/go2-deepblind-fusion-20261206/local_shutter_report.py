"""Report one controlled change to block size and the use of spatially coupled optics."""
from shutter_visibility import rows
from study_data import HERE
from data import read

ROOT = HERE/'local-shutter'
NAMES = {'local_independent':'Независимые участки 8×8',
         'local_coarse_prior':'Участки 8×8 с начальной оценкой по 24×24',
         'local_transport':'Участки 8×8 с переносом света через их границы'}


def section(sheet,tab,num,ci):
    path = ROOT/'transfer/gains.csv'
    if not path.is_file():
        return
    transfer = {(r['after_model'],r['arm']):r for r in rows(path)}
    trial = ROOT/'validation-gains.csv'
    learned = {(r['before_model'],r['after_model'],r['before'],r['after']):r for r in rows(trial)
               if r['before_condition']==r['after_condition']=='native'} if trial.is_file() else {}
    names = [name for name in NAMES if (name,'full') in transfer]
    if not names:
        return
    body = ('<p>Для DeepBlind с тремя цветными поправками сравнили исходный подбор по смазанному изображению '
            'на участках 24×24 и три способа подбора на 8×8. Все сети восстанавливают целый кадр. Прогноз '
            'траектории построен только по датчикам. У всех версий 85 476 обучаемых параметров надстройки. '
            'Положительный процент означает снижение MSE по 1155 сильным кадрам 12 маршрутов из шести '
            'валидационных семейств. В скобках дан парный 95%-й интервал.</p>')
    table = []
    for mode in names:
        trained = learned.get(('fit_observation',mode,'full','full'))
        table.append([NAMES[mode],ci(transfer[mode,'rgb']),ci(transfer[mode,'full']),ci(trained) if trained else 'обучение'])
    body += tab(['Что изменили относительно подбора на 24×24',
                 'Картинка, те же веса','Картинка + траектория камеры + команды + датчики, те же веса',
                 'Тот же полный вход, оба варианта обучены'],table)
    if 'local_independent' in names:
        r = transfer['local_independent','full']
        body += ('<p>При переходе на независимые участки 8×8 без изменения весов MSE полной модели составила '+
                 num(float(r['mse_new']),3)+' против '+num(float(r['mse_base']),3)+' на 24×24. При входе только '
                 'по картинке направление эффекта на этих же кадрах противоположное.</p>')
    key=('local_independent','local_independent')
    if (*key,'rgb','full') in learned:
        body += ('<p>После обучения на 8×8, при одинаковой надстройке, траектория сверх картинки дала '+
                 ci(learned[*key,'rgb','path'])+', команды сверх картинки и траектории '+
                 ci(learned[*key,'path','path_commands'])+', сырые датчики сверх картинки, траектории и команд '+
                 ci(learned[*key,'path_commands','full'])+'. При уже доступных траектории и сырых датчиках команды дали '+
                 ci(learned[*key,'path_sensors','full'])+'.</p>')
    source=HERE/'shutter-signal-replay/local_independent/gains.csv'
    if source.is_file():
        replay={(r['group'],r['intervention']):r for r in rows(source)}
        body+=('<p>На фиксированных весах этой модели собственная траектория камеры по сравнению с чужой '
               'похожей длины дала '+ci(replay['strong','donor_path'])+', собственная команда по сравнению '
               'с чужой похожей амплитуды '+ci(replay['strong','donor_commands'])+
               '. На '+replay['plan_changed_by_delay','late_plan']['frames']+' кадрах, где задержка '
               'изменила доступный план, своевременный план дал '+ci(replay['plan_changed_by_delay','late_plan'])+'.</p>')
    sheet('Помогает ли уменьшение участка с 24×24 до 8×8 при подборе поправки по смазанному кадру?',body)


def observation(sheet,tab,num,ci):
    path=ROOT/'observation/gains.csv'
    if not path.is_file():
        return
    data={(r['arm'],r['mode'],r['before'],r['after']):r for r in rows(path)}
    if ('full','local_transport','real','matched') not in data:
        return
    body=('<p>На тех же 1155 сильных кадрах фиксировали полные веса, признаки наблюдаемой картинки, '
          'траекторию камеры по датчикам, прямые команды и сырые показания датчиков. Внутреннему подбору '
          'коэффициентов давали либо реальный смазанный кадр, либо резкий эталон, заново размытый '
          'собственным оператором сети. Вторая колонка MSE использует эталон только для этой диагностической подмены.</p>')
    table=[]
    for mode,title in [('fit_observation','Независимые 24×24'),('local_independent','Независимые 8×8'),
                       ('local_transport','Связанные 8×8')]:
        v=data['full',mode,'real','matched']
        table.append([title,num(float(v['mse_base']),3),num(float(v['mse_new']),3),ci(v)])
    body+=tab(['Способ подбора при полном входе','MSE выхода, реальное наблюдение',
               'MSE выхода, согласованное с оператором наблюдение','Снижение MSE при подмене'],table)
    r=data['full','local_independent','real','matched']
    gated=data['full','local_independent','matched','matched_unit']
    body+=('<p>Для независимых участков 8×8 замена наблюдения изменила MSE на '+ci(r)+
           ' по принятой шкале снижения ошибки. Если вдобавок задать положительный единичный множитель '
           'поправки вместо обученной амплитуды, эффект относительно согласованного наблюдения равен '+
           ci(gated)+'. Эти оценки отвечают на вопрос о внутреннем механизме. Рабочие результаты соседней '
           'таблицы получены только по информации, доступной к закрытию затвора.</p>')
    f=HERE/'shutter-noise/effects.csv'
    if f.is_file():
        noise={r['effect']:r for r in rows(f) if r['model']=='fit_observation' and r['arm']=='full'}
        if 'total' in noise:
            body+=('<p>Для каждого исходного кадра воспроизвели экспозицию до наложения шума и проверили побитное '
                   'совпадение после повторного наложения шума. При усреднении двух порядков подмены вклад '
                   'снятия шума и дискретизации равен '+ci(noise['noise_average'])+
                   ', вклад замены чистой физической экспозиции согласованным с сетью смазом равен '+
                   ci(noise['optics_average'])+'. Оба выражены в процентах исходной MSE готового RGB. '
                   'Их сумма даёт '+num(float(noise['total']['gain']),3)+'%.</p>')
    sheet('Мешает ли несовпадение наблюдаемого смаза с внутренней моделью экспозиции?',body)


def likelihood(sheet,tab,num,ci):
    p=HERE/'shutter-likelihood/validation-gains.csv'
    if not p.is_file():
        return
    data={(r['before_model'],r['after_model'],r['before'],r['after'],r['before_condition']):r for r in rows(p)}
    comparison=data.get(('precision_global','precision_spatial','full','full','native'))
    if comparison is None:
        return
    tests=[('Модель заново обучена с попиксельными весами. База использует общие для кадра веса',comparison)]
    for tag,title in [('precision_global','На тех же весах сети заменить усреднение по картинке точной картой'),
                      ('shifted','На тех же весах сети заменить сдвинутую карту надёжности правильной')]:
        tests.append((title,data['precision_spatial','precision_spatial','full','full',tag]))
    body=('<p>На входе обеих моделей DeepBlind одна и та же картинка + траектория камеры по датчикам + команды + '
          'сырые датчики. Внутренний подбор поправок учитывает яркость и её изменения вдоль двух осей. '
          'Выходом служит резкий RGB целиком. 1155 сильных кадров шести валидационных семейств, один старт.</p>'+
          tab(['Что изменилось в модели','MSE базы','MSE с картой надёжности','Снижение MSE и 95% ДИ'],
              [[label,num(float(r['mse_base']),3),num(float(r['mse_new']),3),ci(r)] for label,r in tests]))
    step=data['precision_spatial','precision_spatial','path_sensors','full','native']
    body+=('<p>Попиксельное взвешивание по сравнению с целым кадром дало '+ci(comparison)+
           '. При одинаковой попиксельной надстройке прямые команды сверх картинки, траектории и датчиков дали '+
           ci(step)+'.</p><p>Dong, Roth и Schiele в опыте с известным ядром и шумом 1% получили 31,59 дБ при '
           'обучении регуляризатора и 31,89 дБ при добавлении обучаемой модели ошибки наблюдения. '
           'Их задача использует изображение и известное ядро. '
           '<a href="https://openaccess.thecvf.com/content/CVPR2021/papers/Dong_Learning_Spatially-Variant_MAP_Models_for_Non-Blind_Image_Deblurring_CVPR_2021_paper.pdf">Первичная публикация, таблица 3</a>.</p>')
    sheet('Помогает ли оценивать надёжность смаза отдельно в каждом пикселе?',body)


def calibration(sheet,tab,num,ci):
    root=HERE/'calibrated-exposure'
    if not (root/'forward-gains.csv').is_file():
        return
    names={'exposure_rgb_loss':'Только по резкости готового RGB',
           'exposure_aligned':'По RGB и правильной поправке к экспозиции',
           'exposure_displaced':'По RGB и пространственно сдвинутой учебной поправке'}
    corrections={r['architecture']:r for r in rows(root/'forward-gains.csv') if r['arm']=='full'}
    if not corrections:
        return
    data={(r['before_model'],r['after_model'],r['before'],r['after'],r['before_condition']):r
          for r in rows(root/'validation-gains.csv')}
    lines=[]
    for mode,title in names.items():
        if mode not in corrections:
            continue
        image=data[mode,mode,'full','full','off']
        lines.append([title,ci(corrections[mode]),num(float(image['mse_base']),3)+' → '+num(float(image['mse_new']),3),ci(image)])
    body=('<p>На входе DeepBlind и надстройки картинка + траектория камеры по датчикам + команды + сырые '
          'датчики. Перед внутренним подбором коэффициентов на участках 8×8 добавляется поправка к смазанному '
          'наблюдению. В зачёт идут все 1155 сильных кадров шести валидационных семейств. '
          'В каждой строке проверяется включение поправки с теми же весами.</p>'+
          tab(['Как учили поправку','Снижение ошибки воспроизведения смаза','MSE готового RGB до → после',
               'Снижение MSE готового RGB'],lines))
    for mode in ('exposure_aligned','exposure_rgb_loss'):
        if mode in corrections:
            r=data[mode,mode,'rgb','full','native']
            cmd=data[mode,mode,'path_sensors','full','native']
            body+=('<p>При обучении «'+names[mode]+'» все дополнительные входы сверх картинки дали '+
                   ci(r)+'. Прямые команды при доступных траектории и сырых датчиках дали '+ci(cmd)+'.</p>')
            break
    from solution_calibration_analysis import update as solution_analysis
    solution_analysis()
    subspace=HERE/'exposure-subspace/effects.csv'
    if subspace.is_file():
        by_part={r['before']:r for r in rows(subspace)
                 if r['model']=='exposure_aligned' and r['arm']=='full'}
        if {'seen_before','unseen_before','total_before'} <= by_part.keys():
            def decrease(metric):
                r=by_part[metric]
                return float(r['mse_base'])-float(r['mse_new'])
            share=100*decrease('unseen_before')/decrease('total_before')
            share_label=num(share,1)+'%'
            shares=HERE/'exposure-subspace/unused-share.csv'
            if shares.is_file():
                rec=next(r for r in rows(shares) if r['model']=='exposure_aligned' and r['arm']=='full')
                share_label+=' [95% ДИ '+num(float(rec['low']),1)+'; '+num(float(rec['high']),1)+']'
            body+=('<p>На участке 8×8 надстройка переводит 192 цветовых значения в три числа для восстановления. '
                   'При согласованной подсказке ошибка в части сигнала, которую учитывают эти три числа, '
                   'снизилась на '+ci(by_part['seen_before'])+'. На часть сигнала, которую этот расчёт '
                   'отбрасывает, пришлось '+share_label+' абсолютного снижения ошибки моделирования смаза. '
                   'Это объясняет, почему выигрыш во внутренней задаче слабо переносится на RGB у этой модели.</p>')
    sheet('Переносится ли улучшение внутренней модели смаза на готовую картинку?',body)
    root=HERE/'solution-calibration'
    if not (root/'effects.csv').is_file():
        return
    results={r['model']:r for r in rows(root/'effects.csv') if r['base_arm']=='full' and r['base_condition']=='off'}
    labels={'solution_rgb':'По резкому RGB','solution_matched':'По резкому RGB и подсказке в том же участке',
            'solution_displaced':'По резкому RGB и подсказке в соседнем участке'}
    lines=[]
    improved_rgb=0
    improved_command_gain=0
    for mode,title in labels.items():
        changes=root/'input-interactions'/(mode+'.csv')
        if mode not in results or not changes.is_file():
            continue
        diffs={(r['base_arm'],r['new_arm']):r for r in rows(changes)}
        v=results[mode]
        improved_rgb+=float(v['low'])>0
        improved_command_gain+=float(diffs['path_sensors','full']['low'])>0
        def difference(b,a):
            r=diffs[b,a]
            return ci(dict(r,gain=r['estimate'])).replace('%','')
        lines.append([title,num(float(v['mse_base']),5)+' → '+num(float(v['mse_new']),5),ci(v),
                      difference('rgb','full'),difference('path_sensors','full')])
    if lines:
        sheet('Помогает ли поправка к трём коэффициентам извлечь больше из телеметрии?',
              '<p>DeepBlind восстанавливает резкий RGB. В первых двух числовых столбцах на входе картинка + '
              'траектория камеры по датчикам + команды + сырые датчики. Сравнивается одна и та же модель '
              'с выключенной и включённой поправкой к коэффициентам на участке 8×8. В двух последних столбцах '
              'измерено, как включение этой поправки изменило выигрыш от добавления входов. '
              'Все 1155 сильных кадров шести валидационных семейств, по одному обучению на вариант входов.</p>'+
              tab(['Как учили поправку','MSE полного входа до → после','Снижение MSE полного входа, 95% ДИ',
                   'Изменение выигрыша всех сигналов сверх картинки, п. п. [95% ДИ]',
                   'Изменение выигрыша команд сверх картинки + траектории + датчиков, п. п. [95% ДИ]'],lines)+
              '<p>Из '+str(len(lines))+' завершённых способов обучения '+str(improved_rgb)+
              ' дали подтверждённое на этой валидации снижение MSE полного входа. Преимущество прямых команд '
              'при доступных сырых датчиках увеличилось у '+str(improved_command_gain)+
              ' из '+str(len(lines))+' способов по критерию нижней границы парного интервала выше нуля.</p>')



def selection(sheet,tab,num,ci,label):
    root=HERE/'shutter-selection'
    if not (root/'result.json').is_file():
        return
    result=read(root/'result.json')
    rec=rows(root/'transferred-comparisons.csv')
    transferred=next(r for r in rec if r['comparison']=='full_vs_selected_rgb')
    bound=next(r for r in rec if r['comparison']=='reference_selects_full_per_frame')
    own=next(r for r in rec if (r['comparison'],r['base_arm'],r['new_arm'])==('matched','rgb','full'))
    def named(s):
        return label(s.split('/')[-1]) if '/' in s else s
    lock=read(root/'roster.json')
    hashes=read(root/'source-hashes.json')
    def rgb_scores(model):
        return lock['methods'][model]['rgb'][1] if model in lock['methods'] else lock['anchor']['validation']
    equivalent=hashes[rgb_scores(own['base_model'])]==hashes[rgb_scores(transferred['base_model'])]
    table=[['Полная модель по валидации 87','Сильнейшая RGB того же перечня по валидации 87',
            num(float(transferred['mse_base']),3)+' → '+num(float(transferred['mse_new']),3),ci(transferred)]]
    if not equivalent:
        table.append(['Та же полная модель','Только картинка у этой же надстройки',
                      num(float(own['mse_base']),3)+' → '+num(float(own['mse_new']),3),ci(own)])
    table.append(['Для каждого кадра лучший полный выход по резкому эталону','Сильнейшая RGB по валидации 87',
                  num(float(bound['mse_base']),3)+' → '+num(float(bound['mse_new']),3),ci(bound)])
    body=('<p>В проверку вошли '+str(result['models'])+' надстроек DeepBlind, для каждой были сохранены '
          'все пять наборов входов на обеих валидациях, один seed. По 87 историческим кадрам выбраны '
          '«'+named(transferred['base_model'])+'» для картинки и «'+named(transferred['new_model'])+
          '» для картинки + траектории камеры по датчикам + команд + сырых датчиков. Затем фиксированные '
          'веса сравнены на 1155 сильных кадрах из шести других валидационных семейств.</p>'+
          tab(['Как выбран готовый полный кадр','С чем сравнивается','MSE до → после','Снижение MSE и 95% ДИ'],table))
    if equivalent:
        body+='<p>Собственная RGB-версия выбранного полного варианта и выбранная сильнейшая RGB-модель имеют побайтно одинаковые покадровые оценки. Первая строка отвечает на оба сравнения.</p>'
    body+=('<p>Даже зная эталон, выбор одного готового кадра из этой коллекции на данной валидации даёт '
           +num(float(bound['gain']),3)+'%. Если по очереди выбирать RGB и полный вариант на пяти валидационных '
           'семействах, а проверять на шестом, полный вариант даёт '+num(result['held_family_gain']['rgb'],3)+
           '% относительно выбранного RGB. Эти семейства использовались в ходе разработки. Независимые '
           'результаты приведены на первой странице.</p>')
    spatial=root/'spatial/gains.csv'
    if spatial.is_file():
        full={r['method']:r for r in rows(spatial) if r['base_arm']=='selected_rgb' and r['arm']=='full'}
        if 'channel_range' in full:
            body+=('<p>У пяти моделей, чаще остальных дававших лучший полный кадр, простое среднее пяти '
                   'картинок по полному входу дало '+ci(full['mean'])+' сверх той же RGB-базы. При известном '
                   'эталоне выбор одного из пяти выходов для каждого участка 8×8 дал '+ci(full['tile_8'])+
                   ', для каждого пикселя '+ci(full['tile_1'])+'. Даже при независимом выборе любого цвета '
                   'между минимальным и максимальным значениями пяти выходов отдельно в каждом канале '
                   'предел снижения MSE на данной выборке составляет '+num(float(full['channel_range']['gain']),3)+
                   '%. Эта граница относится к перечисленным пяти моделям и выпуклым смесям их готовых цветов.</p>')
    sheet('Можно ли получить 30%, выбирая между уже готовыми изображениями разных надстроек?',body)

