"""Report what a physically fitted edge can recover and what the learned selector actually recovers."""
from study_data import HERE
from shutter_visibility import rows


def section(sheet, tab, num, ci):
    root = HERE/'edge-profile'
    if not (root/'combined/comparisons.csv').is_file():
        return
    separate = {(r['from_source'],r['to_source'],r['before']):r for r in rows(root/'diagnostic/comparisons.csv')
                if r['split']=='validation' and r['before']==r['after']}
    combined = {(r['before'],r['after'],r['choice']):r for r in rows(root/'combined/comparisons.csv')
                if r['split']=='validation'}
    replacement = [separate['rgb','path','edge_central_'+unit] for unit in ('tile','pixel')]
    table = [['Заменить три визуальных профиля тремя профилями по траектории', *map(ci,replacement)]]
    for label,before,after in [
            ('Сохранить три визуальных профиля и добавить три по траектории','rgb','rgb+path'),
            ('При шести профилях заменить чужую траекторию своей','rgb+donor','rgb+path'),
            ('При шести профилях заменить прогноз по датчикам истинной траекторией','rgb+path','rgb+truth')]:
        table.append([label, *[ci(combined[before,after,unit]) for unit in ('tile','pixel')]])
    body = ('<p>Где провести границу между двумя цветами? В смазанной картинке модель подбирает положение границы и '
            'цвета по обе стороны. Три визуальных профиля предполагают три ширины смаза. Ещё три профиля используют '
            'движение камеры, предсказанное по датчикам, при разных глубинах сцены. '
            'В этой диагностике резкий эталон выбирает лучшую поправку к готовому RGB DeepBlind. Выбранный вариант '
            'применяется ко всем трём цветовым каналам. Оценены все 1155 сильных кадров 12 валидационных маршрутов '
            'из шести семейств. Положительное число означает снижение MSE целого кадра.</p>' +
            tab(['Что изменили при выборе по резкому эталону','Один выбор на участок 8×8, снижение MSE [95% ДИ]',
                 'Свой выбор для каждого пикселя, снижение MSE [95% ДИ]'],table) +
            '<p>При выборе на участок своя траектория дала дополнительную пользу относительно траектории другого '
            'семейства с близкой длиной следа. При выборе на каждый пиксель лучший результат дала чужая траектория. '
            'Следовательно, часть улучшения объясняется самим расширением набора вариантов.</p>')
    measured=[]
    correspondence=None
    for folder, recipe, label in [
            (root,'edge_central','восстановление резких границ'),
            (root,'edge_observed','использование повторно смазанных границ'),
            (HERE/'nested-edge','nested_edge','добавление геометрических профилей поверх обученной RGB-модели контуров')]:
        path=folder/'validation-gains.csv'
        if not path.is_file():
            continue
        results={(r['before'],r['after']):r for r in rows(path)
                 if r.get('before_model',recipe)==r.get('after_model',recipe)==recipe}
        if ('rgb','full') in results and ('path_sensors','full') in results:
            both=results['rgb','full']
            measured.append(label+' '+ci(both)+' (MSE '+num(float(both['mse_base']),3)+' → '+num(float(both['mse_new']),3)+')')
        if ('donor_path','full') in results:
            correspondence=results['donor_path','full']
    if measured:
        body+=('<p><b>Рабочий DeepBlind.</b> Переход от картинки к картинке + траектории камеры по датчикам + '
               'командам + сырым датчикам на тех же кадрах, один старт. '+'. '.join(v[:1].upper()+v[1:] for v in measured)+'.</p>')
    if correspondence:
        body+=('<p>У модели с визуальными и геометрическими контурами своя траектория вместо чужой близкой длины '
               'при фиксированных весах дала '+ci(correspondence)+' снижения MSE.</p>')
    body+=('<p>Подбор профилей опирается на метод восстановления границ по одному изображению. '
           'В опыте Go2 смещение границы во время выдержки задаёт прогноз движения камеры. '
           '<a href="https://iacl.ece.jhu.edu/proceedings/cvpr2008/papers/494.pdf">Joshi, Szeliski и Kriegman, CVPR 2008</a>.</p>')
    sheet('Помогает ли траектория точнее восстановить контуры предметов?',body)
