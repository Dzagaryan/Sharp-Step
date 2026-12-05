from pathlib import Path
import json
from design import D
def main():
    rd=lambda p:json.loads(p.read_text())
    z=rd(D/'dev/common-optics.json');audit=rd(D/'dev/rerender.json')
    f=lambda n:f'{n:.3f}'.replace('.',',')
    def effect(m,k):
        v=z['effects'][m][k];return f(v['point'])+' ['+f(v['lo'])+'; '+f(v['hi'])+']'
    rows=z['methods']
    txt=f"""## Что изменяет только оптика на одних и тех же фотонах

Дополнительно воспроизведены из нативных поз и внешней мировой траектории все {z['identical_raw_frames']} RGGB12-экспозиций ветви MHC. У каждой заново полученной мозаики совпал исходный SHA256. К одним байтам применены три замороженных ISP, затем один и тот же детектор. Для обученного ISP изменение полного PSNR к MHC {effect('mhc','psnr')} дБ, к Wiener {effect('wiener','psnr')} дБ. В квадрате 17×17 фотопикселей вокруг истинного центра цели изменение к MHC {effect('mhc','target_db')} дБ. Ошибка горизонтального центра на 300 общих входах — {f(rows['mhc']['epe'])} px192 у MHC, {f(rows['wiener']['epe'])} у Wiener, {f(rows['reg5edge']['epe'])} у обученного ISP. Уменьшение ошибки обученным ISP к MHC {effect('mhc','epe')} px192. Данные разделяют эффект обработки изображения и действие уже изменившейся походки. [Парные разности](dev/common-optics.json) · [Покадровая проверка](dev/common-optics.csv)

На всех 54 основных физических запусках независимо повторён оптический расчёт первого кадра и кадра 25 из сохранённых в журнале PhysX положений и ориентаций. Для всех {audit['frames']} экспозиций совпали все {audit['raw_bytes']} байтов исходной мозаики и все {audit['rgb_channel_values']} цветовых значений, сохранённых реально работавшим зрительным трактом. [Побайтная проверка физика→снимок](dev/rerender.json)"""
    p=D/'README.md';s=p.read_text().split('\n## Что изменяет только оптика')[0].rstrip();p.write_text(s+'\n\n'+txt+'\n')
if __name__=='__main__':main()
