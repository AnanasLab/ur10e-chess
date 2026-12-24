"""Build a local report from observed results, without inventing missing stages."""

import argparse, base64, json, html
from pathlib import Path
import cv2, numpy as np


def table(rows):
    return (
        "<table>"
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(c)) + "</td>" for c in r)
            + "</tr>"
            for r in rows
        )
        + "</table>"
    )


def photo(im):
    return (
        "data:image/jpeg;base64,"
        + base64.b64encode(
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
        ).decode()
    )


def final_section(root, out, adapted=False):
    submission=root/"submission"
    if adapted:
        submission=submission/"rig-adapt"
    def load(path):
        return json.loads(path.read_text()) if path.exists() else None
    real=load(submission/("real-dev.json" if adapted else "real.json"))
    blind=load(submission/"real-heldout.json")
    held=load(submission/"heldout.json")
    game=load(submission/"game6/result.json")
    audit=load(root/"dataset-audit.json")
    if not any((real,blind,held,game)):
        return ""
    heading="Дообучение с исправленной рукой" if adapted else "Основное обучение на RTX 5090"
    sect=[f"<h2>{heading}</h2>"]
    if adapted:
        manifest=load(submission/"sampling.json")
        if manifest:
            sect.append(f"<p>Для дообучения использованы {manifest['train_frames']} исправленных изображений, для валидации — {manifest['valid_frames']}. Перегенерированы все {manifest['close_views']} крупных планов этих двух частей и пять остальных ракурсов для каждой пятой группы расстановок. Сто тестовых расстановок сохранены отдельно.</p>")
    elif audit:
        splits=audit["split"]
        sect.append(f"<p>Сгенерировано {audit['pairs']} исходных кадров с масками. На обучение, валидацию и тест выделено {splits['train']['layouts']}, {splits['valid']['layouts']} и {splits['test']['layouts']} разных расстановок. Все виды одной расстановки остались в одной части.</p>")
    meta=load(root/"rig-review"/("adapted-training.json" if adapted else "final-training.json"))
    if meta:
        sect.append(f"<p>RF-DETR-Seg-2XL на синтетической валидации достиг mask mAP50–95 {100*meta['mask_ap']:.2f}%. Для модели уточнения сохранены веса с минимальной суммарной ошибкой на валидации.</p>")
    scores=[["Реальные видео","Сессии","Моменты","Все 64 клетки верны","Очередь верна","Позиция и очередь с историей","Медиана / P95, с"]]
    for title,data in [("Для отладки",real),("Отложенные",blind)]:
        if data:
            rr=data["rows"]
            ts=[r["seconds"] for r in rr if "seconds" in r]
            scores.append([title,len({r.get("session") for r in rr}),len(rr),sum(r.get("wrong")=={} for r in rr),sum(r.get("turn_ok",False) for r in rr),sum(r.get("history_correct",False) for r in rr),f"{np.median(ts):.2f} / {np.percentile(ts,95):.2f}" if ts else "—"])
    if len(scores)>1:
        sect.extend([table(scores),"<p>Каждый момент сравнивается с записью партии. Колонка с историей учитывает предыдущую подтверждённую позицию и увиденную сторону часов. Время включает чтение кадров из видео. Архивные боковые камеры 640 × 480 не имели подходящей калибровки.</p>"])
    if held:
        n=held["scenes"]
        sect.append(f"<p>Синтетический тест произвольных расстановок, обработано {n} из {held['intended']}. Целиком верна позиция на {held['exact']}, положение клавиши часов на {held['clock_correct']}. Одновременно верны оба результата на {held['exact_position_and_clock']}.</p>")
        clock_states=load(root/"rig-review/clock-states.json")
        if clock_states:
            stable=[r for r in held["rows"] if clock_states[str(r["scene"])]!=0]
            level=[r for r in held["rows"] if clock_states[str(r["scene"])]==0]
            sect.append(f"<p>Для двух крайних положений клавиши сторона прочитана верно в {sum(r.get('clock_state_ok',False) for r in stable)} из {len(stable)} случаев. Промежуточное горизонтальное положение распознано в {sum(r.get('clock_state_ok',False) for r in level)} из {len(level)} случаев.</p>")
        if held.get("render_version")=="calibrated_link_poses":
            training="Дообучение также использовало исправленную кинематику." if adapted else "Полный обучающий набор был сгенерирован до исправления."
            sect.append(f"<p>Все тестовые расстановки перерендерены с исправленным креплением руки. {training}</p>")
        spec=[("board_mm","Центр доски, мм"),("piece_mm","Основание правильно распознанной фигуры, мм"),("clock_case_mm","Центр корпуса часов, мм"),("press_error_mm","Точка нажатия на правильно прочитанной клавише, мм"),("close_heading_deg","Направление коня в преграспе, °"),("runtime_s","Распознавание четырёх видов, с")]
        nums=[["Измерение","Число измерений","Медиана","P95"]]+[[title,val["n"],f"{val['median']:.2f}",f"{val['p95']:.2f}"] for key,title in spec if (val:=held.get(key))]
        sect.append(table(nums))
        sect.append(f"<p>Число близких кадров с конём по разметке — {held['expected_close_knights']}. Ошибки координат указаны для сопоставленных объектов. Пропуски остаются в знаменателе точности позиции.</p>")
    if game:
        rows=[r for r in game["plies"] if r.get("ok")]
        sect.append(f"<p>В шестой партии MuJoCo рука выполнила {game['completed']} из 50 полуходов. На завершённых ходах часы переключились {sum(r['clock_ok'] for r in rows)} раз. Прикосновений к посторонним объектам на этих ходах {sum(len(r['contacts']) for r in rows)}.</p>")
        timing=load(root/"rig-review/render-stats.json")
        if timing:
            groups=timing["adapted" if adapted else "primary"]["groups"]
            if "4" in groups and "1" in groups:
                wide,close=groups["4"],groups["1"]
                sect.append(f"<p>Постоянный рендерер обработал {wide['n']} запросов четырёх камер, медиана {wide['median']:.2f} с, P95 {wide['p95']:.2f} с. Для {close['n']} отдельных крупных планов медиана {close['median']:.2f} с. Время отсчитано от принятия запроса до записи всех его изображений и масок.</p>")
        if game.get("error"):
            sect.append("<p>Причина остановки · "+html.escape(str(game["error"]))+"</p>")
        if rows:
            def timing(key):
                times=[r[key] for r in rows if key in r]
                return [f"{np.median(times):.2f}",f"{np.percentile(times,95):.2f}",f"{sum(times):.2f}"] if times else ["—"]*3
            sect.append(table([["На один полуход","Медиана, с","P95, с","Сумма, с"]]+[[k,*timing(v)] for k,v in [("Перемещение камеры и исполнение по часам MuJoCo","virtual_turn_s"),("Захват, перенос, часы и возврат по часам MuJoCo","sim_s"),("Планирование по настенным часам","plan_s"),("Весь цикл с рендером по настенным часам","wall_turn_s")]]))
        gallery="game6-adapted.html" if adapted else "game6-final.html"
        if (out.parent/gallery).is_file():
            sect.append(f'<p><a href="{gallery}">Открыть покадровую запись этого прогона с четырёх камер</a></p>')
    return "".join(sect)


def render_section(root):
    bench=root/"rig-review/render-benchmark.json"
    if not bench.exists():
        return ""
    runs=json.loads(bench.read_text())
    rows=[["Режим Blender", "Обзор после первого запуска, медиана", "Первый обзор", "Одна камера в преграспе"]]
    modes=[("Последовательно, перезапуск", ["cold", "cold-repeat"]),
           ("Один постоянный процесс", ["1"]), ("Два постоянных процесса", ["2"]),
           ("Четыре постоянных процесса", ["4"])]
    for label,names in modes:
        times=[r["wall_s"] for name in names for r in runs[name][1:] if r["views"]==4]
        first=[runs[name][0]["wall_s"] for name in names]
        close=[r["wall_s"] for name in names for r in runs[name] if r["views"]==1]
        rows.append([label,*[f"{np.median(v):.2f} с" for v in (times,first,close)]])
    frames=[v for r in runs["4"] for v in r["differences"]]
    return ("<h2>Время рендера одного обзора на RTX 5090</h2>"
            "<p>Те же позы MuJoCo, полное разрешение, восемь сэмплов Cycles. После первого запуска сопоставлены четыре обзора с четырёх камер в каждом режиме. Исходный последовательный рендер повторён в начале и конце замера.</p>"+table(rows)+
            f"<p>У четырёх постоянных процессов сверены {len(frames)} кадров, включая крупный план и повтор начальной позы. Различающихся пикселей в масках {sum(v['mask_px'] for v in frames)}. Максимальная по кадрам средняя абсолютная разница RGB {max(v['rgb_mae'] for v in frames):.3f} из 255.</p>")


def make_final(root, out):
    run = root / "submission/rig-adapt"
    game = json.loads((run / "game6/result.json").read_text())
    held = json.loads((run / "heldout.json").read_text())
    real = json.loads((run / "real-heldout.json").read_text())["rows"]
    renders = json.loads((root / "rig-review/render-stats.json").read_text())["adapted"]["groups"]
    moves = [r for r in game["plies"] if r.get("ok")]
    n = len(real)
    scenes = held["intended"]

    def number(value):
        return f"{value:.2f}".replace(".", ",")

    hits = sum(r.get("wrong") == {} for r in real)
    confirmed = sum(bool(r.get("history_correct")) for r in real)
    clock = sum(bool(r.get("turn_ok")) for r in real)
    switches = sum(r["clock_ok"] for r in moves)
    contacts = sum(len(r.get("contacts", [])) for r in game["plies"])
    duration = number(np.median([r["virtual_turn_s"] for r in moves]))
    metrics = [
        ("Шестая партия в MuJoCo",
         f"{game['completed']}/50 полуходов за оба цвета · {switches}/50 переключений часов · {contacts} посторонних касаний"),
        ("Отложенные записи стенда",
         f"Позиция по кадрам {hits}/{n} · позиция и очередь с учётом истории {confirmed}/{n} · сторона часов {clock}/{n}"),
        ("Случайные тестовые расстановки в симуляции",
         f"Все клетки верны в {held['exact']}/{scenes} · позиция и часы одновременно верны в {held['exact_position_and_clock']}/{scenes}"),
        ("Центр основания распознанной фигуры",
         f"Ошибка в симуляции · медиана {number(held['piece_mm']['median'])} мм, 95-й процентиль {number(held['piece_mm']['p95'])} мм"),
        ("Направление головы коня перед захватом",
         f"Ошибка в симуляции · медиана {number(held['close_heading_deg']['median'])}°, 95-й процентиль {number(held['close_heading_deg']['p95'])}° "
         f"({held['close_heading_deg']['n']} из {held['expected_close_knights']} крупных планов)"),
        ("Время в финальной партии",
         f"Движение руки с нажатием часов и возвратом — {duration} с по часам MuJoCo. "
         f"Рендер одного обзора с четырёх камер — {number(renders['4']['median'])} с на RTX 5090. Оба значения — медианы."),
    ]
    sections = [
        ("Локализация доски", "RF-DETR-Seg-2XL выделяет доску, фигуры и часы на изображениях четырёх калиброванных камер. По маске доски и линиям клеток система определяет её положение и поворот. Кисть занимает обзорную позу над доской."),
        ("Позиция и часы", "На выровненном виде сверху сегментатор выделяет отдельные фигуры. ResNet-18 получает фрагмент исходного RGB-кадра и маску, уточняет тип фигуры и центр основания. По калибровке центр переводится в координаты доски. Боковые ракурсы и проекции 3D-моделей уточняют класс. По корпусу и наклону клавиши система определяет, чьи часы идут и куда нажимать."),
        ("Выбор и исполнение хода", "Система сопоставляет наблюдение с предыдущей позицией и легальными ходами. В игровой программе ход выбирает Stockfish. В проверочной партии ходы обеих сторон заданы записью PGN. Перед захватом коня камера кисти крупно снимает голову для уточнения угла губок. Планировщик учитывает геометрию руки, фигур и препятствий. При взятии рука сначала убирает фигуру соперника, затем переносит свою, нажимает часы и возвращается в обзор."),
    ]
    flow = "".join(f"<li><h3>{title}</h3><p>{body}</p></li>" for title, body in sections)
    rows = "".join(f'<tr><th scope="row">{name}</th><td>{value}</td></tr>' for name, value in metrics)
    out.write_text(f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Шахматный робот · итоговое решение</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:32px 22px 56px;max-width:870px;background:#10191d;color:#e1edeb;font:16px/1.55 system-ui,sans-serif}}
h1,h2,h3{{line-height:1.2}}h1{{font-size:clamp(29px,5vw,43px);margin:0 0 30px}}h2{{color:#9bdfc4;font-size:23px;margin:28px 0 14px}}h3{{font-size:17px;margin:0 0 5px}}
ol{{padding-left:1.55em}}li{{padding:0 0 12px 5px}}li::marker{{color:#9bdfc4}}p{{margin:0}}table{{width:100%;border-collapse:collapse}}th,td{{padding:11px 8px;text-align:left;vertical-align:top;border-bottom:1px solid #35464a}}th{{width:38%;font-weight:600}}a{{color:#a7e8ce}}footer{{margin-top:20px}}
@media(max-width:520px){{body{{padding:20px 16px}}th,td{{display:block;width:100%;padding:7px 0}}th{{border:0;padding-bottom:0}}}}
</style></head><body><main id="final-solution"><h1>Шахматный робот</h1>
<section><h2>Архитектура</h2><ol>{flow}</ol></section>
<section><h2>Метрики итоговой версии</h2><table><tbody>{rows}</tbody></table>
<p style="margin-top:12px">Полную партию проверили в симуляции. На реальном стенде качество зрения оценивали по четырём отложенным записям с камер кисти и плеча.</p></section>
<footer><a href="game6-adapted.html">Посмотреть шестую партию Синдаров — Гукеш с четырёх камер</a></footer>
</main></body></html>""", encoding="utf-8")


def make(root, out):
    if (root / "submission/rig-adapt/game6/result.json").is_file():
        make_final(root, out)
        return
    check = json.loads((root / "checks.json").read_text())
    corrected = root/"rig-review/corrected-raw"
    raw = corrected if corrected.is_dir() else root / "pilot-data/raw"
    sample_note = "Показана обучающая расстановка 00002 из набора с исправленной рукой." if raw==corrected else "Показана пилотная расстановка 00002."
    panels = []
    for view in ["search", "aligned", "shoulder_down", "left", "right", "close"]:
        stem = "00002-" + view
        im = cv2.imread(str(raw / (stem + ".jpg")))
        ids = cv2.imread(str(raw / (stem + "-id.png")), 0)
        m = json.loads((raw / (stem + ".json")).read_text())
        labeled = im.copy()
        for k, o in m["objects"].items():
            if o["area"] < 4:
                continue
            col = tuple(map(int, np.random.default_rng(int(k)).integers(50, 250, 3)))
            mask = (ids == int(k)).astype("uint8")
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(labeled, contours, -1, col, 2)
            if "base" in o:
                q = tuple(np.rint(o["base"]).astype(int))
                cv2.circle(labeled, q, 4, (100, 255, 120), -1)
                xy = np.rint(o["full"]).astype(int)
                cv2.rectangle(labeled, tuple(xy[:2]), tuple(xy[2:]), col, 1)
                cv2.putText(
                    labeled,
                    o["name"],
                    q,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (30, 10, 220),
                    2,
                )
        h, w = im.shape[:2]
        size = (min(820, w), int(h * min(820, w) / w))
        panels.append(
            dict(
                view=view,
                wh=f"{w} × {h}",
                rgb=photo(cv2.resize(im, size)),
                labels=photo(cv2.resize(labeled, size)),
            )
        )
    real = json.loads((root / "real-grid.json").read_text())["rows"]
    oracle = json.loads((root / "geometry-cad.json").read_text())
    base = json.loads((root / "replay-baseline/result.json").read_text())
    finished = [r for r in base["plies"] if r.get("ok")]
    smoke = json.loads((root / "smoke.log").read_text().strip().splitlines()[-1])
    header = "Проверка реализации LightFit"
    t = [
        ["Что измерено", "Результат"],
        [
            "Независимые расстановки",
            str(check["scenes"])
            + " · train / valid / test = "
            + str([check["split"][s] for s in ["train", "valid", "test"]]),
        ],
        ["Спецификации кадров", "6 000"],
        ["Локальный пилот на Mac", "18 кадров / 3 сцены, Cycles Metal"],
        [
            "Входы A и маски COCO в локальном пилоте",
            str(check["pilot_inputs"]) + " / " + str(check["pilot_masks"]),
        ],
        [
            "Сеть B, тест на CPU",
            str(smoke["train"]["objects"])
            + " объектов на обновлениях, "
            + str(smoke["valid"]["objects"])
            + " на валидации",
        ],
        ["Локальная проверка", "CPU · функции потерь и оптимизатор"],
    ]
    pending=root/'submission/status.json'
    if pending.exists():
        state=json.loads(pending.read_text())
        t.append(['Локальная очередь на момент сборки отчёта',state['stage']+' · robot-lab'])
    snapshot=root/'server-progress.json'
    if snapshot.exists():
        progress=json.loads(snapshot.read_text())
        t.extend([['Обновление со стенда, UTC',progress['utc']],['RTX 5090 · RGB с соответствующей маской',str(progress['paired_frames'])+' / 6000'],['Готовые веса полного обучения A / B',f'{progress["full_A"]} / {progress["full_B"]}']])
        if progress.get('warm_B'):
            b=progress['warm_B']
            t.append(['Модель B, первые две эпохи на RTX 5090',f"{b['valid']['accuracy']*100:.1f}% правильных классов на {b['valid']['objects']} объектах, 3 синтетические расстановки"])
    game = [
        [
            "Полуход",
            "PGN, UCI",
            "Движение + часы, с",
            "План, с",
            "Время зрения, с",
            "Ошибки фигур",
            "Часы",
        ]
    ]
    for r in finished:
        game.append(
            [
                r["ply"],
                r["move"],
                round(r["sim_s"], 2),
                round(r["plan_s"], 2),
                round(r["perception_s"], 2),
                len(r["wrong"]),
                "✓" if r["clock_ok"] else "—",
            ]
        )
    s = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LightFit · запуск</title><style>
body{background:#10191d;color:#dfeded;max-width:1000px;margin:auto;padding:20px 22px 70px;font:16px/1.55 system-ui}h1,h2{color:#99e8ca}h2{margin-top:30px}td{padding:7px 12px;border-bottom:1px solid #34464b}table{border-collapse:collapse}button,select{background:#20383d;color:#e6f1ef;padding:8px;border:1px solid #54767b;border-radius:6px;margin:3px}img{width:100%;max-height:63vh;object-fit:contain;background:#091013}.scroll{overflow:auto}small{color:#a5bebd}</style><h1>LightFit · проверка реализации</h1>"""
    s += (
        final_section(root,out,adapted=True) + final_section(root,out) + render_section(root) + table(t)
        + f'<h2>Какие данные получились</h2><select id="cam"></select><button id="mode">Маски и полные рамки</button><span id="dim"></span><br><img id="pic" alt="Кадр LightFit"><p>{sample_note} Кнопка переключает RGB и эталонную разметку. Зелёная точка показывает центр основания. Изображения в отчёте уменьшены для просмотра.</p>'
    )
    s += (
        "<h2>Геометрия до обучения</h2><p>Три новые сцены. В данном тесте подаём эталонные маски и точки объектов. Конечные положения доски и фигур рассчитывает геометрия. Этот тест изолирует ошибку преобразований координат.</p>"
        + table(
            [
                [
                    "Сцена",
                    "Виды",
                    "Ошибка центра доски, мм",
                    "Ошибка ориентации, °",
                    "Ошибки в клетках",
                ]
            ]
            + [
                [
                    o["scene"],
                    o["views"],
                    round(o["board_mm"], 3),
                    round(o["board_deg"], 3),
                    len(o["wrong"]),
                ]
                for o in oracle
            ]
        )
    )
    e = [r["mm_vs_archived"] for r in real]
    angles = [abs(r["deg_vs_archived"]) for r in real]
    s += f"<h2>Реальные записи</h2><p>На {len(real)} моментах повторно нашёл доску по RGB с кисти и плеча. Для начальной маски здесь использован цвет, затем выполняется та же геометрическая привязка. Сравнение с сохранённой программной оценкой центра дало медиану {np.median(e):.2f} мм и P95 {np.percentile(e, 95):.2f} мм. Для угла P95 {np.percentile(angles, 95):.2f}°. Независимых физических меток здесь нет.</p>"
    s += f"<h2>Шестая партия · контроль со старыми весами</h2><p>Выполнено {base['completed']} из 50 полуходов. PGN задаёт ход, наблюдения поступают из рендера LightFit, рука двигается в MuJoCo. После каждого полухода оценщик проверяет фигуры, касания и часы. Результаты обученных сетей приведены отдельно по каждому запуску.</p>"
    if base.get("error"):
        s += "<p>Остановка · " + html.escape(base["error"]) + "</p>"
    diagnosis = root / "replay-baseline/diagnosis.json"
    if diagnosis.exists():
        d = json.loads(diagnosis.read_text())
        s += f"<p>Перед {html.escape(d['next_san'])} положение часов прочитано правильно. На e1 зрение назвало белого короля ферзём, на f4 ферзя королём. Оценка физического состояния после предыдущего переноса не нашла расхождений.</p>"
        for sq, label in [("e1", "e1 · белый король"), ("f4", "f4 · белый ферзь")]:
            chip = cv2.imread(str(diagnosis.parent / (sq + ".png")))
            if chip is not None:
                s += f'<figure style="display:inline-block"><img alt="{label}" style="width:150px" src="{photo(chip)}"><figcaption>{label}</figcaption></figure>'
    s += (
        '<details><summary>Все полуходы первого прогона</summary><div class="scroll">'
        + table(game)
        + "</div></details>"
    )
    rpath = root / "real-control.json"
    if rpath.exists():
        rows = json.loads(rpath.read_text())["rows"]
        ok = sum(r.get("wrong") == {} and r.get("clock_ok", False) for r in rows)
        un = sum("error" in r for r in rows)
        s += f"<h2>Разбор позиции на реальных кадрах со старыми весами</h2><p>Верная позиция и очередь хода на {ok} из {len(rows)} наблюдений. Неразрешённых наблюдений {un}. После отказа история остаётся на предыдущей подтверждённой позиции. Поэтому один пропуск может влиять на следующие наблюдения той же сессии. Эталон взят из журнала ходов.</p>"
    after = root / "real-control-exact.json"
    if after.exists():
        rows = json.loads(after.read_text())["rows"]
        ok = sum(r.get("wrong") == {} and r.get("clock_ok", False) for r in rows)
        s += f"<p>После исправления разбора точного совпадения с легальным ходом правильны {ok} из {len(rows)} наблюдений. Оставшиеся три кадра показывают одну и ту же позицию после 5…Nc6. В первый раз старая сеть пропустила пешку b7, метод по силуэту нашёл на b7 белую пешку. Эти записи использовались для отладки.</p>"
        chip = cv2.imread(str(root / "real-b7.jpg"))
        if chip is not None:
            s += f'<figure><img style="width:min(100%,480px)" alt="Клетка b7 с кисти и плеча" src="{photo(chip)}"><figcaption>Реальные камеры · клетка b7 с кисти и плеча. Кольцо обозначает геометрический центр клетки.</figcaption></figure>'
    extra = root / "replay-journal/result.json"
    if extra.exists():
        run = json.loads(extra.read_text())
        s += '<p><a style="color:#99e8ca" href="game6-control.html">Открыть покадровый просмотр партии с четырёх камер →</a></p>'
        rr = [r for r in run["plies"] if r.get("ok")]
        s += f"<h2>Шестая партия с учётом истории</h2><p>Повторный контроль со старыми весами, второй оценкой по силуэтам и новым сопоставлением с законными переходами. Завершено {run['completed']} / 50 полуходов.</p>"
        if rr:
            tm = [r["sim_s"] for r in rr]
            s += f"<p>Время переноса, часов и возврата по часам симулятора · медиана {np.median(tm):.2f} с, P95 {np.percentile(tm, 95):.2f} с. Часы переключились {sum(r['clock_ok'] for r in rr)} раз на {len(rr)} завершённых полуходах.</p>"
        if run.get("error"):
            s += "<p>Остановка · " + html.escape(run["error"]) + "</p>"
        s += (
            "<details><summary>Ходы и время</summary>"
            + table(
                [["№", "Ход", "Решение", "Время симулятора, с", "Время плана, с"]]
                + [
                    [
                        r["ply"],
                        r["move"],
                        r.get("recognizer", ""),
                        round(r["sim_s"], 2),
                        round(r["plan_s"], 2),
                    ]
                    for r in rr
                ]
            )
            + "</details>"
        )
    learned = []
    for title, path in [('Первые 30 сцен, A и B', root/'real-warm.json'), ('A на 30 сценах, B на 200',root/'real-middle.json'), ('Те же веса, основная камера кисти и стерео часов',root/'real-primary.json'), ('Обе модели на 200 сценах',root/'real-midA.json'),('Те же веса, контуры CAD в независимых ракурсах',root/'real-shape.json'), ('Полный датасет',root/'submission/real.json'),('Отложенные записи партии 11',root/'submission/real-heldout.json')]:
        if path.exists():
            rows=json.loads(path.read_text())['rows']
            learned.append([title,len(rows),sum(x.get('wrong')=={} for x in rows),sum(x.get('turn_ok',False) for x in rows),sum(x.get('wrong')=={} and x.get('turn_ok',False) for x in rows),sum(x.get('history_correct',False) for x in rows),round(float(np.median([x['seconds'] for x in rows])),2) if rows else '—'])
    if learned:
        s+="<h2>Новый каскад на исходных MP4</h2><p>Три записи шестой партии использовались при разработке. Записи одиннадцатой партии отложены для отдельного теста. Камеры кисти и плеча. Позицию и очередь сравниваем с журналом. Учитываются все отмеченные моменты, включая отказы. Время включает декодирование кадров.</p>" + table([['Модели','Моменты','Позиция с камеры','Очередь верна','Позиция и очередь','Позиция и очередь с историей','Медиана, с']]+learned)
    for title,path in [('Первые веса',root/'game6-warm.json'),('Первый проход с B на 200 сценах',root/'game6-middle.json'),('Захват и перенос коня',root/'game6-close.json'),('Обе модели на 200 сценах',root/'game6-midA.json'),('Полный датасет',root/'submission/game6/result.json')]:
        if path.exists():
            r=json.loads(path.read_text())
            s+=f"<h2>Обученный каскад в симуляции · {title}</h2><p>Завершено {r['completed']} / 50 полуходов. "+html.escape(str(r.get('error') or 'Проход завершён.'))+'</p>'
    trained200=root/'game6-trained-200.json'
    if trained200.is_file():
        q=json.loads(trained200.read_text()); moves=[v for v in q['plies'] if v.get('ok')];times=[v['virtual_turn_s'] for v in moves]
        old_game="game6-trained-before-rig.html" if (out.parent/"game6-trained-before-rig.html").exists() else "game6-trained.html"
        s+=f'<h2>Шестая партия с весами на 200 сценах</h2><p>Завершено {q["completed"]} из 50 полуходов, {sum(v["clock_ok"] for v in moves)} переключений часов, {sum(len(v["contacts"]) for v in moves)} посторонних касаний. Камера, перенос, нажатие и возврат заняли {np.median(times):.2f} с по медиане и {np.percentile(times,95):.2f} с по P95 симулированного времени.</p><p><a href="{old_game}">Открыть исходный прогон с четырёх камер</a></p>'
        s+='<p>В исходном прогоне рендер переносил основание руки вместе с камерой. На сравнении показаны одна поза после 34-го полухода до и после исправления и архивное фото крепления. <a href="robot-mount-comparison.jpg">Сравнить изображения</a>.</p>'
    motion = root / "motion-fixed.json"
    capture_rows=[["Записи для контрольных весов на 200 сценах","Отмечено позиций","Все клетки верны без истории","Позиция и очередь с историей"]]
    for label,name in [("Три записи шестой партии","rig-recordings.json"),("Четыре отложенные записи","rig-recordings-heldout.json")]:
        path=root/"rig-review"/name
        if path.exists():
            moments=json.loads(path.read_text())["rows"]
            capture_rows.append([label,len(moments),sum(r.get("wrong")=={} for r in moments),sum(r.get("history_correct",False) for r in moments)])
    if len(capture_rows)>1:
        s+="<h2>Реальные камеры с настройками исправленного контрольного прогона</h2><p>Использованы те же веса, распознавание типа по внешнему виду и сопоставление позиций по истории. Угол головы коня в преграспе уточняет контур CAD.</p>"+table(capture_rows)
    for name,label in [("rig-cad-real.json","Записи для отладки"),("rig-cad-blind.json","Отложенные записи")]:
        path=root/"rig-review"/name
        if path.exists():
            rows=json.loads(path.read_text())["rows"]
            s+=f"<p>{label} при включённой штатной сверке классов с проекциями CAD. Верно целиком без истории {sum(r.get('wrong')=={} for r in rows)} из {len(rows)} позиций, с учётом истории и очереди хода {sum(r.get('history_correct',False) for r in rows)} из {len(rows)}.</p>"
    first_b=root/"rig-review/first-full-b-real.json"
    if first_b.exists():
        rows=json.loads(first_b.read_text())["rows"]
        s+=f"<p>Полная модель сегментации и первая эпоха уточняющей модели на полном наборе. На тех же трёх записях для отладки целиком верны {sum(r.get('wrong')=={} for r in rows)} из {len(rows)} позиций без истории. С историей и видимой стороной часов верны {sum(r.get('history_correct',False) for r in rows)} из {len(rows)}.</p>"
    paired_path=root/"rig-review/result.json"
    if paired_path.is_file():
        paired=json.loads(paired_path.read_text())
        moves=[m for m in paired["plies"] if m.get("ok")]
        s+="<h2>Повтор шестой партии с исправленной рукой</h2>"
        s+=f"<p>Обе сети сохранили исходные веса прогона на 200 сценах. Заново отрендеренные кадры поступали в распознавание в ходе игры. Выполнено {paired['completed']} из 50 полуходов, переключений часов {sum(m['clock_ok'] for m in moves)}, посторонних касаний на завершённых ходах {sum(len(m['contacts']) for m in moves)}.</p>"
        if paired.get("error"):
            s+="<p>Причина остановки · "+html.escape(str(paired["error"]))+"</p>"
    mask_audit=root/"rig-review/mask-differences.json"
    if mask_audit.exists():
        change=json.loads(mask_audit.read_text())
        stats=change["views"].values()
        s+=f"<p>На {change['paired_native_frames']} парных кадрах тестовых расстановок сравнили исходную и исправленную разметку при тех же камерах. Маска руки изменилась на {sum(v['changed_arm'] for v in stats)} кадрах, видимая маска хотя бы одной фигуры на {sum(v['changed_pieces'] for v in stats)}, доски на {sum(v['changed_board'] for v in stats)}, часов на {sum(v['changed_clock'] for v in stats)}.</p>"
    for filename,title,gallery in [("heading-result.json","Уточнение по границам на RGB",None),("silhouette-result.json","Уточнение по RGB и маске коня","game6-rig.html"),("cad-result.json","Штатная сверка классов по 3D-моделям и крупный план коня","game6-rig-cad.html")]:
        heading_path=root/"rig-review"/filename
        if not heading_path.is_file():
            continue
        run=json.loads(heading_path.read_text())
        moves=[m for m in run["plies"] if m.get("ok")]
        s+=f"<h2>{title}</h2>"
        s+=f"<p>После крупного плана сеть оценивает направление головы, затем оно уточняется по контуру CAD на RGB. Завершено {run['completed']} из 50 полуходов. Часы переключились {sum(m['clock_ok'] for m in moves)} раз. Зарегистрировано посторонних касаний {sum(len(m.get('contacts',[])) for m in run['plies'])} за всю попытку.</p>"
        if run.get("error"):
            s+="<p>Причина остановки · "+html.escape(str(run["error"]))+"</p>"
        if gallery and (out.parent/gallery).is_file() and run["completed"]==50:
            s+=f'<p><a href="{gallery}">Открыть эту партию с четырёх камер</a></p>'
    readback=root/'game-readback-raw.json'
    if readback.exists():
        rr=json.loads(readback.read_text())['rows'];n=len(rr)
        s+=f'<p>Повторное чтение {n} положений с учётом начального и конечного кадра. Старая сеть сама правильно восстановила {sum(r.get("raw_wrong")==[] for r in rr)} полных позиций. После учёта второго измерения и истории совпали позиция и очередь хода в {sum(r.get("wrong")==[] and r.get("clock_ok",False) for r in rr)} случаях. Эталон предъявлялся только при оценке.</p>'
    if motion.exists():
        rows = json.loads(motion.read_text())
        s += (
            "<h2>Проверка координат на руке MuJoCo</h2><p>Два отдельных испытания из начальной позиции. Ориентиры поданы из эталонных проекций. Для коня включён близкий вид. Силы и время относятся к симулятору.</p>"
            + table(
                [
                    [
                        "Ход",
                        "Время с перемещением камеры, с",
                        "Ошибки клеток",
                        "Посторонние касания",
                        "Часы",
                    ]
                ]
                + [
                    [
                        r["move"],
                        round(r["camera_and_move_s"], 2),
                        len(r["wrong"]),
                        len(r["contacts"]),
                        r["clock_ok"],
                    ]
                    for r in rows
                    if "ok" in r
                ]
            )
        )
    if (root / "A-loss.log").exists():
        r = json.loads((root / "A-loss.log").read_text().strip().splitlines()[-1])
        s += f"<h2>Техническая проверка обучения A</h2><p>Штатный загрузчик RF-DETR прочитал {r['instances']} экземпляров одного кадра. На CPU выполнен один шаг оптимизатора с функциями потерь классов, рамок и масок. Начальные веса случайные, обновлялись выходные слои. Этот опыт не измеряет качество распознавания.</p>"
    s += (
        "<script>const rows="
        + json.dumps(panels)
        + """;const cam=document.getElementById('cam'),pic=document.getElementById('pic'),mode=document.getElementById('mode');let show=false;rows.forEach((r,i)=>cam.add(new Option(r.view,i)));function draw(){let r=rows[cam.selectedIndex];pic.src=show?r.labels:r.rgb;document.getElementById('dim').textContent=r.wh;mode.textContent=show?'Показать RGB':'Маски и полные рамки'}mode.onclick=()=>{show=!show;draw()};cam.onchange=draw;draw();</script></html>"""
    )
    out.write_text(s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    make(a.root, a.output)
