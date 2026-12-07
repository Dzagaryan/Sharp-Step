"""Report direct input clipping separately from errors of the camera trajectory predictor."""
from shutter_visibility import rows
from study_data import HERE

ROOT=HERE/'telemetry-range'


def section(sheet,tab,num,ci):
    census=ROOT/'validation-ranges.csv'
    if not census.is_file():
        return
    r=rows(census)
    def count(k):
        return sum(int(x[k])>0 for x in r)
    body=('<p>На входе деблюрера DeepBlind с двумя решениями обратной задачи нормированные значения выше +8 '
          'и ниже −8 прежде обрезались до границы диапазона. На '+str(count('sensor_values'))+' из '+str(len(r))+
          ' сильных валидационных кадров хотя бы одно физическое показание датчика вышло за границу. '
          'Заданные скорости корпуса, целевые углы суставов или заданная скорость плана вышли за границу '
          'на '+str(count('command_values'))+' кадрах. Технические поля доставки и времени исключены из этих двух подсчётов. '
          'Во всех опытах траекторию камеры предсказывает одна и та же сеть по датчикам без команд. Все сравниваемые обучения '
          'начинаются с одних весов DeepBlind, ранее дообученных по RGB.</p>')
    file=ROOT/'effects.csv'
    effects=rows(file) if file.is_file() else []
    by={(r['contrast'],r['model'],r['arm'],r['base_model'],r['base_encoding']):r for r in effects if r['group']=='strong'}
    names={'path_commands':'Картинка + траектория камеры + команды','path_sensors':'Картинка + траектория камеры + сырые датчики',
           'full':'Картинка + траектория камеры + команды + сырые датчики'}
    values=[]
    positive=0
    for arm,title in names.items():
        aligned=by.get(('varying_vs_constant','tail_amplitude',arm,'tail_average','tail_average'))
        if aligned is None:
            continue
        retrained=by['retrain','tail_amplitude',arm,'clipped','clipped']
        fixed=by['fixed_weights','tail_amplitude',arm,'tail_amplitude','tail_average']
        positive+=float(fixed['low'])>0
        values.append([title,num(float(aligned['mse_base']),3)+' → '+num(float(aligned['mse_new']),3),
                       ci(aligned),ci(fixed),ci(retrained)])
    if values:
        body+=('<p>Сравниваем три версии с одинаковым числом параметров и бюджетом обучения. За порогом '
               'первая обрезает значение, вторая подставляет среднее превышение по учебным примерам этого канала, '
               'третья сохраняет величину данного превышения с логарифмическим сжатием. '
               'Выходом служит целый резкий RGB8. Положительные значения означают снижение MSE.</p>'+
               tab(['Прямые входы DeepBlind','MSE среднего → верного превышения',
                    'Верное превышение сверх среднего, разные обучения [95% ДИ]',
                    'Верное превышение сверх среднего, одни веса [95% ДИ]',
                    'Верное превышение сверх прежней отсечки, разные обучения [95% ДИ]'],values)+
               '<p>На одних весах величина пика в данном кадре дала выигрыш с нижней границей интервала выше нуля '
               'для '+str(positive)+' из '+str(len(values))+' проверенных наборов входов.</p>')
    else:
        body+=('<p>Потеря величины пика встречается достаточно часто, чтобы проверить её влияние на конечный RGB. '
               'Идёт сравнение исходной отсечки, среднего превышения для канала и фактического превышения в данном кадре '
               'на одной и той же архитектуре.</p>')
    sheet('Теряется ли полезная для изображения информация при ограничении пиков телеметрии?',body)
