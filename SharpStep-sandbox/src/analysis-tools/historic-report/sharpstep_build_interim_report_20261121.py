from pathlib import Path
import json
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from PIL import Image as PILImage


root = Path("/home/robotics/humanoid_ws/projects/SharpStep-sandbox")
output = root / "SharpStep-interim-report-2026-11-21.pdf"
runs = root / "runs"
font_root = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("Report", str(font_root / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("ReportBold", str(font_root / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("Report", normal="Report", bold="ReportBold")
ink = colors.HexColor("#18263A")
muted = colors.HexColor("#43536A")
accent = colors.HexColor("#075D67")
line = colors.HexColor("#D7E0E7")
pale = colors.HexColor("#EEF5F6")
styles = {
    "title": ParagraphStyle("title", fontName="ReportBold", fontSize=27, leading=31, textColor=ink, spaceAfter=9),
    "page": ParagraphStyle("page", fontName="ReportBold", fontSize=21, leading=26, textColor=ink, spaceAfter=12),
    "intro": ParagraphStyle("intro", fontName="Report", fontSize=11.4, leading=16.0, textColor=muted, spaceAfter=12),
    "heading": ParagraphStyle("heading", fontName="ReportBold", fontSize=12, leading=16, textColor=accent,
                              spaceBefore=9, spaceAfter=5, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Report", fontSize=9.7, leading=14.25, textColor=ink, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="Report", fontSize=8.65, leading=12, textColor=ink),
    "tablehead": ParagraphStyle("tablehead", fontName="ReportBold", fontSize=8.3, leading=11.6,
                                textColor=colors.white),
    "small": ParagraphStyle("small", fontName="Report", fontSize=8.0, leading=11.4, textColor=muted, spaceAfter=6),
}
width = A4[0] - 96
flow = []


def p(content: str, kind="body") -> Paragraph:
    return Paragraph(content, styles[kind])


def add(content: str, kind="body") -> None:
    flow.append(p(content, kind))


def rows(values, widths) -> None:
    table = Table([[p(cell, "tablehead" if j == 0 else "cell") for cell in row]
                   for j, row in enumerate(values)], colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ink),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
        ("LINEBELOW", (0, 0), (-1, -1), .35, line),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    flow.append(table)
    flow.append(Spacer(1, 8))


def figure(relative: str, caption: str, cap_height: float) -> None:
    path = runs / relative
    with PILImage.open(path) as opened:
        w, h = opened.size
    scale = min((width - 3) / w, cap_height / h)
    picture = Image(str(path), width=w * scale, height=h * scale)
    picture.hAlign = "CENTER"
    flow.append(picture)
    flow.append(Spacer(1, 4))
    add(caption, "small")


def val(case: str, name="metrics.json") -> dict:
    return json.loads((runs / case / name).read_text(encoding="utf-8"))


def number(value, places=2) -> str:
    return f"{value:.{places}f}".replace("-", "−").replace(".", ",")


def effect(entry) -> str:
    low, high = entry["interval_95_percent"]
    return f'{number(entry["reduction_percent"])}% · {number(low)} … {number(high)}%'


def link(url: str, name: str) -> str:
    return f'<link href="{escape(url)}" color="#075D67">{escape(name)}</link>'


first = val("novelty-confirmation-v1")
adaptive = val("adaptive-confirmation-v1")["groups"]["primary_flat_wave"]["comparisons"]
force = val("force-trigger-confirmation-v1")["primary_flat_wave"]["full_comparisons"]
contrast = val("adaptive-confirmation-v1", "sensor_contrasts.json")["contrasts"]["full_vs_joints"]
octo = val("octosense-confirmation-v1")["pooled_descriptive"]
angular = val("octosense-angular-test-v1")["overall"]
hindsight = val("octosense-angular-hindsight-v1", "bounds.json")
jeplo = val("jeplo-motion-v1")["metrics"]
trace = val("camera-trace-dryrun-v1", "verification.json")
fig1 = "force-trigger-confirmation-v1/force_trigger.png"
fig2 = "octosense-confirmation-v1/octosense_replay.png"

add("SharpStep", "title")
add("Промежуточный исследовательский отчёт", "page")
add("21 ноября 2026 · Выбор момента экспозиции шагающего робота", "intro")
add("Проверяли, добавляют ли суставные энкодеры и датчики лап информацию к IMU и команде движения. "
    "Планировщик использует доступные измерения, прогнозирует движение камеры и выбирает старт экспозиции "
    "из пяти допустимых моментов.")
add("<b>Итог.</b> Материала достаточно для отчёта о проверке гипотезы. Симуляция показывает умеренный "
    "выигрыш в части условий. Сильные базовые методы и открытая запись реальных кадров ограничивают вывод. "
    "Контролируемый пилот с измеренной выдержкой остаётся открытым.")
add("Подтверждающие прогоны Go2 в IsaacLab", "heading")
add("Снижение p95 смаза означает улучшение. В правой колонке приведён парный 95% интервал. "
    "Во всех сериях использована выдержка 20 мс и один кадр на 100-миллисекундный слот.", "small")
rows([
    ("Серия", "С чем сравнивали полный прогноз", "Снижение p95 · интервал"),
    ("Первое подтверждение · 62 прогона", "Обучаемый прогноз по IMU и команде", effect(first["primary_comparisons"]["imu_command"])),
    ("Серия переключения · 91 прогон", "Обучаемый прогноз по IMU и команде", effect(adaptive["full_vs_imu_command"])),
    ("Новая серия · 90 прогонов", "Обучаемый прогноз по IMU и команде", effect(force["imu_command"])),
    ("Та же серия", "Реактивное правило баланса опоры", effect(force["reactive_forces"])),
    ("Та же серия", "Гироскоп за 5 мс до возможного старта", effect(force["reactive_gyro"])),
], [142, 183, width - 325])
figure(fig1, "Полный прогноз против базовых методов. Новые отложенные прогоны на плоскости и волнах.", 165)
add("Близкая реализация AIST запускает съёмку по балансу опоры. Вклад SharpStep оценивается по тому, "
    "что дают прогноз и отдельные источники сигналов при одинаковом кадровом бюджете. " +
    link("https://github.com/isri-aist/ros_biped_synchronizer/tree/e938ec82c83f119259864f05455eef5ec8ba156f",
         "Реализация AIST") + ".", "small")

flow.append(PageBreak())
add("Отдельные сигналы и перенос", "page")
add("Что дали суставы и датчики лап", "heading")
add(f'В серии на 91 прогоне добавление суставов к IMU и команде дало {number(adaptive["joints_vs_imu_command"]["reduction_percent"])}%. '
    f'Добавление только датчиков лап дало {number(adaptive["contacts_vs_imu_command"]["reduction_percent"])}%. '
    f'Датчики лап сверх суставов дали {number(contrast["reduction_percent"])}% с интервалом от '
    f'{number(contrast["interval_95_percent"][0])}% до {number(contrast["interval_95_percent"][1])}%. '
    'Гипотеза о большем выигрыше суставов на прямой в отдельном тесте осталась неопределённой.')
add(f'Адаптивное переключение снизило p95 на {number(adaptive["adaptive_all_vs_imu_command"]["reduction_percent"])}% '
    f'против IMU с командой. При постоянном полном наборе снижение составило '
    f'{number(adaptive["full_vs_imu_command"]["reduction_percent"])}%.')
rows([
    ("Источник и проверка", "Результат", "Предел применимости"),
    ("JEPLO · прогноз ориентации на 100 мс",
     f'{number(jeplo["EIL_Mask2"]["imu"][-1]["orientation_rmse_deg"], 3)}° → '
     f'{number(jeplo["EIL_Mask2"]["imu_joints"][-1]["orientation_rmse_deg"], 3)}° на Mask2 и '
     f'{number(jeplo["EIL_Stairs"]["imu"][-1]["orientation_rmse_deg"], 3)}° → '
     f'{number(jeplo["EIL_Stairs"]["imu_joints"][-1]["orientation_rmse_deg"], 3)}° на Stairs.',
     "Два маршрута Go2. Эталонная траектория mocap и телеметрия без команд и RGB."),
    ("OctoSense · 1 440 реальных пар на режим",
     f'Стереосовпадения {number(octo["imu_command"]["mean_stereo_matches"])} → '
     f'{number(octo["full"]["mean_stereo_matches"])} на кадр. Доля сохранённых треков '
     f'{number(100*octo["imu_command"]["track_survival"])}% → {number(100*octo["full"]["track_survival"])}%.',
     "Отбор из записи Go2-W. Выдержка по кадрам неизвестна."),
    ("OctoSense · 5 760 расчётных окон по 20 мс",
     f'Полный набор относительно IMU с джойстиком дал {effect(angular["temporal_comparisons"]["full_vs_imu_command"])}. '
     f'Предел с известным движением на той же сетке составил {number(hindsight["max_relative_reduction_percent"]["imu_command"])}%.',
     "Поворот по гироскопу. Интервал описывает вариацию внутри одного выезда."),
], [141, 193, width - 334])
figure(fig2, "Отбор реальных кадров OctoSense. Точки отражают шесть отрезков одной отложенной записи.", 183)
add("Открытые данные " + link("https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset", "JEPLO") + " и " +
    link("https://huggingface.co/datasets/anthonytec2/OctoSense", "OctoSense") + ".", "small")

flow.append(PageBreak())
add("Аппаратный пилот", "page")
add("Что нашли на лабораторном ПК", "heading")
add("Проверены рабочие и пользовательские каталоги, доступные точки монтирования, архив передачи SharpStep, "
    "ROS bags, HDF5, видеозаписи и журналы меток. Найдены исходные материалы, открытые JEPLO и OctoSense и "
    "синтетические тестовые журналы. Архив с реальными кадрами, измеренной выдержкой и согласованной "
    "телеметрией среди проверенных файлов отсутствует. ОС не показывает локально подключённую USB-камеру. "
    "Состояние камер вне ПК требует отдельной проверки.")
add("Что готово", "heading")
add("Изолированный стенд использует существующий IsaacLab в отдельных контейнерах. Для расчётов применены "
    "Python, NumPy, SciPy и OpenCV. Зафиксированы модели, параметры, разбиение и хеши. "
    "Потоковый планировщик воспроизвёл 59 340 архивных решений по шести режимам.")
add(f'Импорт аппаратных фронтов и сопоставление по ID кадра проверены на {trace["paired_frames"]} синтетических '
    'кадрах с разными часами. Анализатор обнаружил потерю изображения, слишком короткую выдержку и ошибку '
    'синхронизации. Контрольные суммы исходного проекта и лабораторной конфигурации совпали. '
    'Готовность камеры и канала телеметрии проверяется на выбранном оборудовании.')
add("Критерий следующей вехи", "heading")
rows([
    ("Этап", "Проверяемый результат"),
    ("1. Найти запись или согласовать оборудование",
     "Архив контролируемых повторов либо робот, камера с управляемым триггером и выходом или метками "
     "экспозиции, синхронная телеметрия IMU, команды, суставов и нагрузок лап."),
    ("2. Измерить работу камеры",
     "Пробная запись с проверенными общими часами, измеренными фактическим стартом и выдержкой 20 мс, "
     "контролем задержки и пропусков. Зафиксировать усиление и настройки."),
    ("3. Пройти один сопоставимый блок",
     "Один маршрут и шесть режимов. Около 10 кадров/с, интервалы 80–120 мс, равный бюджет, отсутствующие "
     "кадры учитываются. Посчитать долю сохранённых треков по кадрам."),
    ("4. Подготовить итоговую серию",
     "Выбрать число повторов по вариативности пилота. Отдельно зафиксировать набор и порядок маршрутов "
     "для слепой проверки, включая смены движения и поверхности."),
], [172, width - 172])
add("Ориентир по пилоту — одна рабочая сессия после подключения и синхронизации камеры. "
    "Готовую совместимую запись можно проверить в тот же рабочий день. Календарная дата зависит от доступности данных.")
add("Команды и пути к результатам — README.md в каталоге projects/SharpStep-sandbox. "
    "Данные и метрики каждой серии сохранены в каталоге runs.", "small")


def furniture(canvas, doc):
    canvas.saveState()
    canvas.setLineWidth(.6)
    canvas.setStrokeColor(line)
    canvas.line(48, A4[1] - 35, A4[0] - 48, A4[1] - 35)
    canvas.line(48, 40, A4[0] - 48, 40)
    canvas.setFont("Report", 8.5)
    canvas.setFillColor(muted)
    canvas.drawString(48, 25, "SharpStep  /  Промежуточный отчёт")
    canvas.drawRightString(A4[0]-48, 25, str(doc.page))
    canvas.restoreState()


doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=48, rightMargin=48, topMargin=52, bottomMargin=54,
                        title="SharpStep. Промежуточный исследовательский отчёт", author="SharpStep")
doc.build(flow, onFirstPage=furniture, onLaterPages=furniture)
