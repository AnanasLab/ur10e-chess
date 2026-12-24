"""Static packaging checks on the two local pages and the exported H.264 file."""
import json,re,subprocess,sys
from pathlib import Path
from html.parser import HTMLParser


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.buttons=[]
        self.path=path
        self.feed(path.read_text())
        self.close()

    def handle_starttag(self,tag,attributes):
        opts=dict(attributes)
        for key in ["href","src"]:
            if key in opts:
                assert (self.path.parent/opts[key]).is_file(), opts[key]
        if tag=="button":
            self.buttons.append(opts)


def check(folder):
    movie=folder/"game6.mp4"
    report=json.loads((folder/"verified.json").read_text())
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=codec_name,nb_frames,duration,r_frame_rate,width,height",
        "-of","json",str(movie)]))["streams"][0]
    assert stream['r_frame_rate']=="15/1" and stream["codec_name"]=="h264"
    assert (stream["width"],stream["height"])==(1280,768)
    assert int(stream['nb_frames'])==report["frames"] and movie.stat().st_size==report['streams']['game6']['bytes']
    assert abs(float(stream['duration'])-report["frames"]/15)<.001
    index=Page(folder/"index.html")
    timeline=[float(b["data-t"]) for b in index.buttons if "data-t" in b]
    assert len(timeline)==51 and all(abs(t*15-c["frame"])<.0001 for t,c in zip(timeline,report["chapters"]))
    labels=re.findall(r'<b>(.*?)</b>',(folder/'index.html').read_text())
    assert labels[:3]==['e4','c5','Nf3'] and labels[-2:]==['Qxc4','Итог']
    assert {b["data-v"] for b in index.buttons if "data-v" in b}=={"1","2","4","8"}
    table=Page(folder/"angles.html")
    assert {(int(b["data-a"]),int(b["data-e"])) for b in table.buttons}=={(a,e) for a in range(-20,21,5) for e in range(-2,3)}
    print(stream,len(timeline),len(table.buttons))

if __name__=="__main__":check(Path(sys.argv[1]))
