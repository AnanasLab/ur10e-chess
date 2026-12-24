"""Build an offline contact sheet browser for physically simulated game-six observations."""

import argparse, json, base64
from pathlib import Path
import cv2, chess.pgn
from data import P

CSS = """body{margin:0 auto;padding:18px 22px 45px;max-width:1040px;background:#10191d;color:#eaf4f2;font:16px/1.5 system-ui}h1{font-size:clamp(26px,4vw,42px);margin:16px 0 2px}h2{font-size:22px;margin:12px 0}a{color:#96e7ce}input{width:100%;accent-color:#87dfc4}button,select{font:inherit;border:1px solid #42605b;border-radius:5px;background:#1d342f;color:#eaf4f2;padding:4px 12px}figure{margin:10px auto}img{display:block;object-fit:contain;height:min(54vh,540px);width:100%;background:#081112}small{color:#a0bcb5}header,nav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}#stat{font-variant-numeric:tabular-nums}"""


def signature(path):
    return [{k:v for k,v in json.loads(line).items() if k!="output"} for line in path.read_text().splitlines()]

def make(root, output, run="replay-journal"):
    folder=root/run
    report = json.loads((folder / "result.json").read_text())
    pgn = chess.pgn.read_game((P / "match6/game.pgn").open())
    b = pgn.board()
    labels = ["Начальная позиция"]
    for m in pgn.mainline_moves():
        n = b.fullmove_number
        labels.append(str(n) + ("." if b.turn else "…") + b.san(m))
        b.push(m)
    views = ["wrist", "shoulder_down", "left", "right"]
    rows = []
    for i in range(report["completed"] + 1):
        imgs = []
        stem=f"{i:02}"
        if report["mode"]=="trained":
            for tag in ["-alternate","-aligned"]:
                if (folder/(stem+tag+'.jobs')).exists():
                    stem+=tag;break
        for name in views:
            p = folder / f"{stem}-{name}.jpg"
            if not p.exists() and report["mode"]=="trained":
                m=folder/(stem+'.jobs')
                if m.exists():
                    for other in root.glob("game6*/"+m.name):
                        candidate=other.parent/p.name
                        if candidate.is_file() and signature(m)==signature(other):
                            p=candidate;break
            if not p.exists() and i==0 and report["mode"]!="trained":
                p = root / "replay-baseline" / f"{i:02}-{name}.jpg"
            if not p.exists():
                break
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            ratio = min(1, 720 / w)
            im = cv2.resize(
                im, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA
            )
            imgs.append(
                "data:image/jpeg;base64,"
                + base64.b64encode(
                    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
                ).decode()
            )
        if len(imgs) != len(views):
            break
        r = report["plies"][i - 1] if i else {}
        rows.append(
            dict(
                title=labels[i],
                images=imgs,
                sim=r.get("virtual_turn_s",r.get("sim_s")),
                plan=r.get("plan_s"),
                perception=r.get("perception_s"),
                clock=r.get("clock_ok"),
            )
        )
    body = f"""<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Шестая партия · камеры</title><style>{CSS}</style><body><header><a href="training-run.html">← Отчёт об эксперименте</a><small>LightFit · MuJoCo · контроль со старыми весами</small></header><h1>Шестая партия через камеры</h1><p>Каждая остановка ползунка показывает доску из обзора после завершения полухода. Положение фигур и клавиши часов сохраняет физическая симуляция. Камеры между этими моментами здесь не показаны.</p><nav><button id="prev">←</button><b id="title"></b><button id="next">→</button><select id="cam"><option>Кисть</option><option>Плечо</option><option>Слева</option><option>Справа</option></select></nav><figure><img id="frame" alt="Кадр симуляции"><figcaption id="stat"></figcaption></figure><input id="slide" type="range" min="0" max="{len(rows) - 1}" value="0" aria-label="Полуход"><p>Завершено {report["completed"]} из 50 полуходов. Новые обученные веса в этом прогоне не использовались.</p><script>const rows="""
    js = """;const by=id=>document.getElementById(id);function draw(){let i=+by('slide').value,r=rows[i];by('title').textContent=i+' · '+r.title;by('frame').src=r.images[by('cam').selectedIndex];by('stat').textContent=i?'Перенос, часы и возврат '+r.sim.toFixed(2)+' с по часам симулятора. Планирование '+r.plan.toFixed(2)+' с. Состояние часов '+(r.clock?'подтверждено.':'не подтверждено.'):'До первого хода.'}function step(v){let el=by('slide');el.value=Math.min(rows.length-1,Math.max(0,+el.value+v));draw()}by('prev').onclick=()=>step(-1);by('next').onclick=()=>step(1);by('slide').oninput=by('cam').onchange=draw;draw();</script></body></html>"""
    if report['mode']=='trained':
        if len(rows)!=report['completed']+1:raise ValueError(f'Missing rendered view at {len(rows)}')
        body=body.replace('контроль со старыми весами','физический прогон с обученными A и B')
        body=body.replace('Новые обученные веса в этом прогоне не использовались.', 'Распознавание выполняли обученные модели A и B.')
        js=js.replace('Перенос, часы и возврат','Камера, перенос, часы и возврат')
    # The recording station rotates the two inverted fixed sensors for playback.
    js=js.replace("by('frame').src=", "by('frame').style.transform=by('cam').selectedIndex>=2?'rotate(180deg)':'';by('frame').src=")
    output.write_text(body + json.dumps(rows, ensure_ascii=False) + js)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--run",default="replay-journal")
    a = p.parse_args()
    make(a.root, a.out,a.run)
