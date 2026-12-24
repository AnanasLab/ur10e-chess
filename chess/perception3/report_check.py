"""Verify the delivered HTML as served locally, exercising both states of all six views."""

import json, sys, subprocess, tempfile, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

path = Path(sys.argv[1])
data = path.read_text()
output = []
ready = threading.Event()
js = """<script>(async()=>{try{let n=0;for(let i=0;i<6;i++){cam.selectedIndex=i;cam.dispatchEvent(new Event('change'));for(let j=0;j<2;j++){await pic.decode();if(pic.naturalWidth<=0)throw Error('invalid image');n++;mode.click()}}for(let i of document.querySelectorAll('figure img'))await i.decode();await fetch('/ok',{method:'POST',body:JSON.stringify({n,details:document.querySelectorAll('details').length})});}catch(e){await fetch('/ok',{method:'POST',body:JSON.stringify({error:String(e)})})}})()</script>"""
game = 'id="slide"' in data or "id=slide" in data
final_solution = 'id="final-solution"' in data
if final_solution:
    js = """<script>(async()=>{const root=document.getElementById('final-solution');await fetch('/ok',{method:'POST',body:JSON.stringify({headings:[...root.querySelectorAll('h2')].map(h=>h.textContent),steps:root.querySelectorAll('li').length,metrics:root.querySelectorAll('tbody tr').length,gallery:root.querySelector('footer a').getAttribute('href')})})})()</script>"""
if game:
    js = """<script>(async()=>{try{let n=0,slider=document.getElementById('slide'),cam=document.getElementById('cam'),im=document.getElementById('frame');for(let i=0;i<=Number(slider.max);i++){slider.value=i;slider.dispatchEvent(new Event('input'));for(let c=0;c<cam.options.length;c++){cam.selectedIndex=c;cam.dispatchEvent(new Event('change'));await im.decode();if(im.naturalWidth<=0)throw Error('invalid image');let a=new DOMMatrix(getComputedStyle(im).transform==='none'?undefined:getComputedStyle(im).transform);if(Math.abs(a.a-(c>=2?-1:1))>1e-5||Math.abs(a.d-a.a)>1e-5)throw Error('incorrect playback orientation');n++}}await fetch('/ok',{method:'POST',body:JSON.stringify({n})})}catch(e){await fetch('/ok',{method:'POST',body:JSON.stringify({error:String(e)})})}})()</script>"""


class Site(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html;charset=utf-8")
        self.end_headers()
        self.wfile.write(data.replace("</html>", js + "</html>").encode())

    def do_POST(self):
        output.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(204)
        self.end_headers()
        ready.set()


s = ThreadingHTTPServer(("127.0.0.1", 0), Site)
threading.Thread(target=s.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as temp:
    proc = subprocess.Popen(
        [
            sys.argv[2],
            "--headless",
            "--disable-gpu",
            "--disable-background-networking",
            "--no-first-run",
            "--user-data-dir=" + temp,
            f"http://127.0.0.1:{s.server_port}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ready.wait(45)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        s.shutdown()
print(output)
assert len(output) == 1
if final_solution:
    assert output[0]["headings"] == ["Архитектура", "Метрики итоговой версии"]
    assert output[0]["steps"] == 3 and output[0]["metrics"] == 6
    assert (path.parent / output[0]["gallery"]).is_file()
else:
    assert output[0].get("n") == (204 if game else 12)
    if not game: assert output[0]["details"] >= 1
