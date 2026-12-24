"""Write a self-contained angular tolerance table from the 45 logged physics trials."""
from pathlib import Path
import json, sys, math

def write(folder):
    rows=[json.loads(s) for s in (folder/'knight_trials.jsonl').read_text().splitlines()]
    data={(x['deg'],x['mm']):x for x in rows}
    assert len(data)==len(rows)==45
    def pct(cond):
        selected=[x['placed'] for x in rows if cond(abs(x["deg"]))]
        return f'{sum(selected)} из {len(selected)}'
    def f(v):
        return f'{v:.1f}'.replace('.',',').replace('-','−')
    def limit(mm):
        return math.degrees(math.asin((19.00964-2*mm)/math.hypot(10,28.35))-math.atan2(10,28.35))
    cells=[]
    for e in range(-2,3):
        cells.append(f'<tr><th scope="row">{e:+d} мм</th>')
        for a in range(-20,21,5):
            item=data[a,e]
            kind='pass' if item['placed'] else 'fail'
            result='На f3' if item['placed'] else 'Срыв'
            cells.append(f'<td><button class="{kind}" data-a="{a}" data-e="{e}">{result}<small>{f(item["close_error"])}°</small></button></td>')
        cells.append('</tr>')
    page="""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Конь · 45 физических переносов</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e141a;color:#ecf0f3;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1110px,94%);margin:38px auto}h1{font-size:clamp(28px,4vw,40px);font-weight:550;letter-spacing:-.03em;line-height:1.15;margin:10px 0 16px}
h2{font-size:20px;font-weight:600;margin:26px 0 4px}p{color:#bdcad3;max-width:880px;margin:6px 0 15px}
header,a{color:#94dfce;font-size:14px}a{text-underline-offset:4px}section{overflow:auto}
table{width:100%;min-width:730px;border-spacing:5px;table-layout:fixed}td{padding:0}th{font-size:14px;font-weight:550;color:#c5cfda}
button{color:#e8f4f4;border:1px solid transparent;border-radius:6px;padding:10px 0;cursor:pointer;width:100%;font:inherit;font-weight:550}
button small{display:block;font-weight:400;opacity:.8}button.pass{background:#154c44}button.fail{background:#663839}
button.active,button:hover{border-color:white}#detail{padding:16px;background:#1a252d;border-radius:6px;min-height:84px;font-size:15px}
#detail span{color:#c3d6e0;display:block;margin-top:3px}footer{margin-top:24px}strong{font-weight:600;color:#ecf0f3}code{background:#1b2731;padding:5px}
.summary{display:grid;grid-template-columns:repeat(3,1fr);margin:25px 0;gap:12px}
.summary div{border-top:1px solid #3b484f;padding:12px 0;color:#aab8c3}
.summary strong{display:block;font-size:clamp(19px,3vw,26px)}
</style>
<main><header>SORBONNE　/　ISAAC PHYSX　·　g1 → f3</header>
<h1>Как угол влияет на захват коня</h1>
<p>Во всех 45 испытаниях рука выполняла одну траекторию. Менялись только поворот коня и поперечное смещение его головы. Позиции задавались в физике. Камеры не управляли этими пробами.</p>
<div class="summary"><div>0°, ±5°, ±10°<strong>@a</strong></div><div>±15°<strong>@b</strong></div><div>±20°<strong>@c</strong></div></div>
<p>Столбцы показывают исходное отклонение от поперечного хвата. В ячейках указан угол после сжатия. Выберите ячейку, чтобы увидеть высоту подъёма и зазор.</p>
<section><table><thead><tr><th>Смещение</th>@heads</tr></thead><tbody>@cells</tbody></table></section>
<div id="detail" aria-live="polite"></div>
<h2>Сколько нужно места</h2>
<p>Для прямоугольника 28,35 × 10 мм и раскрытия 19,01 мм поперечная проекция вместе с ошибкой центра e должна поместиться между губками.</p>
<p><code>28,35 |sin θ| + 10 cos θ + 2 |e| ≤ 19,01</code></p>
<p>При смещениях 0, 1 и 2 мм границы составляют @limits соответственно. Это оценка до контакта. При сжатии конь может повернуться или выскользнуть.</p>
<h2>Как проверялся результат</h2>
<p>Один конь, без соседних фигур, 480 шагов физики в секунду, трение доски 0,5. Успех требует подъёма более чем на 10 мм и постановки на f3 без опрокидывания. Каждая комбинация проверена один раз. Для оценки надёжности на реальном роботе нужны отдельные испытания.</p>
<footer><a href="knight_trials.jsonl">Все 45 измерений</a></footer>
</main><script>
const data=@data,buttons=Array.from(document.querySelectorAll('button')),detail=document.querySelector('#detail');
const num=n=>n.toLocaleString('ru-RU',{maximumFractionDigits:2});
function set(b){buttons.forEach(x=>x.classList.toggle('active',x===b));const x=data.find(o=>o.deg===+b.dataset.a&&o.mm===+b.dataset.e);
detail.innerHTML='<strong>'+num(x.deg)+'°, смещение '+num(x.mm)+' мм　·　'+(x.placed?'Перенесён на f3':'Перенос не выполнен')+'</strong><span>После сжатия '+num(x.close_error)+'°　·　Зазор '+num(x.gap_mm)+' мм　·　Подъём '+num(x.lift_mm)+' мм　·　'+(x.rectangle_fit?'Прямоугольник проходит':'Расчётная ширина больше зазора')+'</span>'}
buttons.forEach(b=>b.onclick=()=>set(b));set(buttons.find(b=>b.dataset.a==='-15'&&b.dataset.e==='1'))
</script></html>"""
    for k,v in {'@heads':''.join(f'<th>{d}°</th>' for d in range(-20,21,5)), '@cells':''.join(cells),'@limits':', '.join('±'+f(limit(e))+'°' for e in range(3)),'@a':pct(lambda a:a<=10),'@b':pct(lambda a:a==15),'@c':pct(lambda a:a==20),'@data':json.dumps(rows)}.items():
        page=page.replace(k,v)
    (folder/'angles.html').write_text(page)

if __name__=="__main__":write(Path(sys.argv[1]))
