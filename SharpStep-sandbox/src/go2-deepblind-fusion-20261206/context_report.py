"""Compare the achieved and mathematically possible gain from mixing two RGB contexts."""
from study_data import HERE
from shutter_visibility import rows


def section(sheet,tab,num,ci):
    root=HERE/'context-selection'
    bounds=root/'bounds/validation/gains.csv'
    if not bounds.is_file():
        return
    bounds={r['after']:r for r in rows(bounds)}
    diagnostics={r['after']:r for r in rows(root/'diagnostic/validation/gains.csv')}
    fixed=diagnostics['constant']
    feasible=bounds['reference_choice']
    limit=bounds['tile_floor']
    table=[
        ['Один коэффициент для всех участков. Получен на обучении',num(float(fixed['mse_new']),3),ci(fixed)],
        ['Свой коэффициент на каждый участок, выбран по резкому эталону',num(float(feasible['mse_new']),3),ci(feasible)],
        ['Теоретический предел для любого выбора коэффициента','не ниже '+num(float(limit['mse_new']),3),
         'не выше '+num(float(limit['gain']),3)+'% на этой выборке']]
    body=('<p>Один DeepBlind с одними RGB-весами восстанавливает кадр дважды. При обработке участками 96×96 '
          'MSE составила '+num(float(fixed['mse_base']),3)+', а при обработке целиком — '+
          num(float(diagnostics['native']['mse_new']),3)+'. Селектор смешивает эти две картинки, выбирая '
          'один коэффициент от 0 до 1 для каждого участка 8×8. Все три канала используют один коэффициент. '
          'На выходе всегда полный резкий RGB. Оценены 1155 сильных кадров 12 маршрутов из шести валидационных семейств.</p>'+
          tab(['Как выбирали смесь','MSE готовой картинки','Снижение MSE относительно обработки участками'],table)+
          '<p>Предел учитывает округление RGB8. Он действует даже при известном резком эталоне. Цель 30% на этих '
          'кадрах недостижима путём такого смешивания двух фиксированных RGB-вариантов.</p>')
    result=root/'validation-gains.csv'
    if result.is_file():
        gains={(r['before'],r['after']):r for r in rows(result)}
        main=gains['rgb','full']
        body+=('<p>Обученный селектор получил MSE '+num(float(main['mse_base']),3)+
               ' по одной картинке и '+num(float(main['mse_new']),3)+' по картинке + траектории камеры по датчикам + '
               'командам + сырым датчикам. Реальный вклад всех сигналов '+ci(main)+'. Отдельно траектория дала '+
               ci(gains['rgb','path'])+', команды сверх траектории '+ci(gains['path','path_commands'])+
               ', сырые датчики сверх траектории и команд '+ci(gains['path_commands','full'])+
               '. Команды при наличии траектории и сырых датчиков дали '+ci(gains['path_sensors','full'])+
               '. Относительно обученной RGB-версии того же селектора потолок улучшения на этих кадрах равен '+
               num(100*(1-float(limit['mse_new'])/float(main['mse_base'])),3)+'%.</p>')
    sheet('Может ли выбор между обработкой участками и целым кадром дать 30%?',body)


def adaptation(sheet,tab,num,ci):
    root=HERE/'frame-adaptation'
    if not (root/'validation-gains.csv').is_file():
        return
    rec=rows(root/'validation-gains.csv')
    learned={(r['before'],r['after'],r['before_condition']):r for r in rec
             if r['before_model']==r['after_model']=='fit_observation' and r['after_condition']=='native'}
    if ('rgb','full','native') not in learned:
        return
    full=learned['rgb','full','native']
    body=('<p>DeepBlind создаёт три поля поправок RGB. Для каждого участка 24×24 выбирается сочетание полей, '
          'которое после повторного размытия лучше объясняет цвета наблюдаемого кадра. В рабочем режиме используются '
          'только картинка и доступные к закрытию затвора входы. Измерена MSE целого кадра на 1155 сильных кадрах '
          '12 валидационных маршрутов из шести семейств, один старт.</p>'+
          '<p>По картинке MSE составила '+num(float(full['mse_base']),3)+'. По картинке + траектории камеры по '
          'датчикам + командам + сырым датчикам MSE составила '+num(float(full['mse_new']),3)+'. Все сигналы дали '+
          ci(full)+' снижения ошибки. Прямые команды сверх картинки и траектории дали '+ci(learned['path','path_commands','native'])+
          ', после добавления к картинке, траектории и сырым датчикам '+ci(learned['path_sensors','full','native'])+
          '. Включение подбора по экспозиции на тех же полных весах дало '+ci(learned['full','full','without_fit'])+'.</p>')
    arms=[]
    columns=[]
    for arm,title in [('rgb','Картинка'),('full','Картинка + траектория камеры + команды + датчики')]:
        path=root/'diagnostic/fit_observation'/arm/'gains.csv'
        if path.is_file():
            columns.append(title)
            arms.append({(r['before'],r['after']):r for r in rows(path)})
    if arms:
        steps=[('Сменить рабочий подбор на подбор по эталону. Те же участки и диапазон','native','gate_24'),
               ('При известном эталоне расширить диапазон коэффициентов до [−3, 3]','gate_24','wide_24'),
               ('При известном эталоне выбирать коэффициенты на 8×8 вместо 24×24','wide_24','wide_8')]
        body+=tab(['Что изменили в выборе поправки',*columns],
                  [[title,*[ci(arm[b,a]) for arm in arms]] for title,b,a in steps])
        body+='<p>В таблице показано, сколько ещё допускают уже созданные цветовые поля при подсказке резкого эталона. Это диагностический выигрыш.</p>'
    shifted=next((r for r in rec if r['before_model']=='fit_shifted_observation' and r['after_model']=='fit_observation'
                  and r['before']==r['after']=='full' and r['before_condition']==r['after_condition']=='native'),None)
    if shifted:
        body+='<p>При одинаковом полном входе обучение на пространственно правильном наблюдении вместо сдвинутого дало '+ci(shifted)+'.</p>'
    body+=('<p>Подход использует идею адаптации к одному смазанному изображению. '
           '<a href="https://openaccess.thecvf.com/content/CVPR2021/papers/Chi_Test-Time_Fast_Adaptation_for_Dynamic_Scene_Deblurring_via_Meta-Auxiliary_Learning_CVPR_2021_paper.pdf">Chi и др., CVPR 2021</a>.</p>')
    sheet('Что ограничивает подбор новых цветовых поправок по экспозиции?',body)


def sources(sheet,tab,ci):
    labels={'edge_central':'Положение резкого контура','edge_observed':'Повторно смазанный контур',
            'nested_edge':'Визуальные и геометрические контуры','context_gate':'Смешивание двух областей контекста'}
    base=HERE/'direct-controller-replay'
    if not all((base/k/'gains.csv').is_file() for k in labels):
        return
    records=[]
    for key,label in labels.items():
        by={(r['group'],r['intervention']):r for r in rows(base/key/'gains.csv')}
        timing=by['plan_changed_by_delay','late_plan']
        records.append([label,*[ci(by['strong',s]) for s in ('body','joint_targets','plan')],ci(timing)])
    body=('<p>На входе каждого DeepBlind — картинка + траектория камеры по датчикам + команды + сырые '
          'датчики. Веса, кадр и прогноз движения фиксированы. Первые три сравнения включают один источник '
          'после его отключения. Оценены все 1155 сильных кадров, 12 маршрутов, 6 валидационных семейств. '
          'В последнем сравнении тот же план доставляется вовремя или на 250 мс позже. Приведены все '+
          timing['frames']+' кадров, для которых это изменило вход, из '+timing['routes']+' маршрутов и '+
          timing['families']+' семейств. Числа — снижение MSE целой восстановленной картинки, рядом парные 95%-е интервалы.</p>'+
          tab(['Надстройка полного DeepBlind','Заданная скорость корпуса','Целевые углы суставов',
               'План поворота','Своевременный план по сравнению с задержанным'],records)+
          '<p>Знак эффекта зависит от надстройки. При совместном использовании визуальных и геометрических контуров '
          'своевременность плана дала небольшой выигрыш на кадрах с изменившимся пакетом. При смешивании двух областей '
          'контекста интервал для того же сравнения включает ноль. Покадровые значения и подгруппы смен команд '
          'сохранены в direct-controller-replay.</p>')
    sheet('Какие составляющие прямой команды изменили качество готовой картинки?',body)
