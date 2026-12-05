"""Concretize the prospectively registered conditional test before the first test execution."""
import hashlib
from datetime import datetime,timezone
from setup import D,read,make
if __name__=='__main__':
    gate=read(D/'gate.json')
    if not gate['pass']:raise SystemExit('DEV thresholds were missed; no test generated')
    if (D/'test'/'runs').exists():raise RuntimeError('Test already started')
    make('test')
    spec=read(D/'test'/'design.json')
    arms=', '.join(spec['arms'])
    protocol=f"""# Независимое подтверждение по зарегистрированным воротам DEV

Заморожено {datetime.now(timezone.utc).isoformat()}. Источник назначений — сохранённый до DEV setup.py, 24 новых семьи с 99432100 по 99432123 и по два фактически исполненных направления. После заморозки считываются новые траектории. Для каждой из трёх поверхностей восемь независимых стартов. Временная фаза систематически связана с поверхностью и отдельная причинная оценка их различия не назначена.

Из разрешённых обычных вариантов DEV выбрал {gate['best']}; полный набор теста — {arms}. До внешнего открытия числовые настройки, веса и сбросы не меняются. Первая первичная разность — абсолютная ошибка {gate['best']} минус ошибка plan. Вторая — ошибка mpc минус ошибка plan. Критерий подтверждения требует нижней 95-процентной границы парного семейного интервала Стьюдента выше нуля в обеих разностях. Разницы 0,50 и 0,20 px192 оцениваются отдельно. Равный вес по семейству и двум его направлениям. Видимость и боковой ход сообщаются с тем же направлением, порогами и знаменателем как на DEV. Чужое раннее направление действует только в зрительном контуре, мотор получает подлинный боковой план. Успешная выдача во время движения равняется записи реальных углов Isaac и принятой локальным потребителем цифровой копии. Метрика расположения центра оценивается по физике, её значения недоступны управлению.
"""
    (D/'test'/'FREEZE.md').write_text(protocol)
    files=['test/design.json','test/FREEZE.md','gate.json','setup.py','native.py','policy.py','evaluate.py','system.json','../../../assets/go2-rough/policy.pt']
    (D/'test'/'freeze.sha256').write_text(''.join(hashlib.sha256((D/p).read_bytes()).hexdigest()+'  '+p+'\n' for p in files))
