"""One shared capture per device. Fragmented MP4 keeps completed GOPs on interruption."""
import json, os, subprocess, time, threading
from pathlib import Path
import numpy as np
import cv2 as cv
from cameras import Feed,camera_service_idle,open_overview
from camera_rig import DEVICES, NATIVE_SIZES, OVERVIEW

VIEWS = {i: (DEVICES[i]["stream"], NATIVE_SIZES[i]) for i in OVERVIEW}
VIEWS[4] = (DEVICES[4]["stream"], (640, 480))
FPS=15

def plain(value):
    """Use the same numeric representation in both journals and SSH replies."""
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


class Writer:
    def __init__(self,folder,i,size):
        self.i=i
        self.n=0
        self.last=0.
        self.start=None
        self.stamps=(folder/(VIEWS[i][0]+'.csv')).open('w',buffering=1)
        self.stamps.write('monotonic_s,first_frame,count\n')
        self.p=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{size[0]}x{size[1]}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-g',str(FPS),'-movflags','+frag_keyframe+empty_moov+default_base_moof',str(folder/(VIEWS[i][0]+'.mp4'))],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL)
    def push(self,t,im):
        if self.start is None or t<self.start:return
        count=round((t-self.start)*FPS)+1-self.n
        if count<=0:return
        if count>FPS*4:raise RuntimeError('camera stalled')
        if self.i in (0,1):im=cv.rotate(im,cv.ROTATE_180)
        buf=im.tobytes()
        for _ in range(count):self.p.stdin.write(buf)
        self.stamps.write(f'{t:.6f},{self.n},{count}\n')
        self.n+=count
        self.last=t
    def close(self):
        try:
            self.p.stdin.close()
        finally:
            self.stamps.close()
            try:self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill();self.p.wait()
        if self.p.returncode:raise RuntimeError(f'encoder {self.i} exited {self.p.returncode}')

class Recording:
    def __init__(self,label):
        self.folder=Path.home()/'chess-recordings'/(time.strftime('%Y%m%d-%H%M%S')+'-'+label+'-'+str(os.getpid()))
        self.folder.mkdir(parents=True,mode=0o700)
        self.feeds={};self.writers={};self.warnings=[]
        self.events=(self.folder/'moves.jsonl').open('w',buffering=1)
        self.start=None
    def log(self,event,**kw):
        t=time.monotonic()
        self.events.write(json.dumps(dict(event=event,time=time.time(),video_s=None if self.start is None else t-self.start,**kw),ensure_ascii=False,default=plain)+'\n')
    def open(self):
        if not camera_service_idle():raise RuntimeError('cameras busy')
        def register(feed):
            self.feeds[feed.i] = feed
        overview = open_overview(register)
        extra = Feed(4, VIEWS[4][1], 6)
        register(extra)
        if extra.read(timeout=10).shape[1::-1] != VIEWS[4][1]:
            raise RuntimeError(f"shoulder_other: получено {extra.profile}")
        for i, (name, size) in VIEWS.items():
            f = self.feeds[i]
            self.writers[i]=Writer(self.folder,i,size)
            f.sink=self.writers[i]
            self.log('camera',name=name,profile=f.profile,serial=DEVICES[i]["serial"],
                     usb_serial=DEVICES[i]["usb_serial"],rotated_180=i in (0, 1))
        self.start=time.monotonic()+.2
        for w in self.writers.values():w.start=self.start
        until=time.monotonic()+10
        while min(w.n for w in self.writers.values())<FPS and time.monotonic()<until:time.sleep(.05)
        self.check()
        self.log('started')
        return overview
    def check(self):
        for i,w in self.writers.items():
            f=self.feeds[i]
            if w.p.poll() is not None or not f.thread.is_alive() or time.monotonic()-w.last>2:
                raise RuntimeError(f'Запись {VIEWS[i][0]} прервана. {f.error}')
    def close(self):
        errors=[]
        for f in self.feeds.values():f.stop.set()
        for f in self.feeds.values():f.close()
        for i,w in self.writers.items():
            try:w.close()
            except Exception as e:errors.append(str(e))
            self.log('closed',name=VIEWS[i][0],frames=w.n)
        self.log('end',errors=errors)
        self.events.close()
        if errors:raise RuntimeError(str(errors))

if __name__=='__main__':
    import contextlib,fcntl
    with (Path.home()/'basketball/.policy.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with contextlib.closing(Recording('camera-test')) as r:
            print(r.folder,flush=True)
            r.open()
            for _ in range(12):time.sleep(1);r.check()
