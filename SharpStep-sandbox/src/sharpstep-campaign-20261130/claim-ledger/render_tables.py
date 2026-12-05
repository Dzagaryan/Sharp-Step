"""Render readable tables and hash the exact primary files consumed by the audit."""
from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent
B=H.parent.parent
s=json.loads((H/'stats.json').read_text())
names={'original':'Номинальная рукопись','twist':'Трёхосевой прогноз Go2','physical':'GrandTour, 100 мс','camera':'Камерная специализация, перекрёстное обучение','odom':'Геометрическая реставрация','timely':'Своевременная и правильная координата','fid':'Чтение действительного ID','mount':'Упреждение подвеса','north':'Прежний оператор POST','exposure':'Выбор выдержки','landmark':'Предсказание ориентира','pointing':'Вычисленная точка и достигнутый угол','restored90':'Полнокадровое восстановление, 90 миров, 50 e⁻'}
lines=['# Маршрутные разности и воспроизводимость','', 'Положительная разность означает улучшение. Пусть в выборке W побед, T ничьих, L поражений. Основной знаменатель W+T+L. В точном двухстороннем 95% интервале Clopper–Pearson единица должна быть независимым сравнимым назначением. Для перекрёстной проверки камеры интервал со звёздочкой даёт только ориентир при независимости. Для блоков одной поездки межмиссионный интервал отсутствует. Обобщение с фиксированной смеси профилей на иное распределение требует новой выборки. Диапазон удаления — средняя разность после исключения любого одного источника. Процентили эмпирические; порог в последнем столбце относится к индивидуальной разности и отличается от критерия для доверительной нижней границы среднего. Дополнительные условные интервалы на W/(W+L) и худший источник хранятся в stats.json.', '']
def fmt(x):return f'{x:.4f}'.rstrip('0').rstrip('.')
for pref,title in names.items():
 lines+=['## '+title,'','| Сравнение | Единица измерения | W/T/L | 95% ДИ частоты побед | Среднее | Q10 / Q50 / Q90 | После удаления | Выше или равно порогу |','|---|---|---:|---|---:|---|---|---|']
 for k,v in s.items():
  if k.split('_')[0]!=pref:continue
  ci=v['cp95'];flag='*' if v['interval_model']=='cross_fit_descriptive' else '';c='—' if ci is None else '–'.join(f'{x*100:.1f}%' for x in ci)+flag
  t='—' if 'clear_cut' not in v else f"{v['clear_cut']}/{v['n']} ≥{fmt(v['practical_cut'])}"
  lines.append('| '+' | '.join([k[len(pref)+1:].replace('_',' '),v['measure'],f"{v['wins']}/{v['ties']}/{v['losses']}",c,fmt(v['mean']),' / '.join(map(fmt,v['q10_q50_q90'])),' … '.join(map(fmt,v['delete_one_range'])),t])+' |')
 lines.append('')
(H/'CONTRASTS.md').write_text('\n'.join(lines)+'\n')
def checksum(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
 return h.hexdigest()
with (H/'inputs.sha256').open('w') as f:
 for name in (H/'analysed-inputs.txt').read_text().splitlines():f.write(checksum(B/name)+'  '+name+'\n')
