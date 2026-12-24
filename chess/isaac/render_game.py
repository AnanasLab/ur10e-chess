"""Second pass. Render every recorded 1/15 s state without resampling moves or rerunning the policy."""
import subprocess, concurrent.futures as cf, math
from game_isaac import (np, cv2, json, time, argparse, contextlib, Path, SimpleNamespace,
                         configure, Renderer, model, Config, CALIBRATIONS, camera_poses, chess, replay11)

FPS=15
ORDER=('wrist','shoulder_down','left','right')
LABEL=('WRIST','SHOULDER','LEFT','RIGHT')


def timeline(root, report):
    moves=replay11.game(6)
    if not (report.get('success') and report.get('completed')==len(moves)==50 and
            len(report['steps'])==len(moves) and report.get('final_observed')):
        raise RuntimeError('Full movie requires a successful observation run and final camera check')
    b=chess.Board()
    chunks=[]
    frames=0
    ticks=0
    for i in range(len(moves)+1):
        history=root/f"trajectory-{i:02}.npz"
        with np.load(history) as f:
            n=len(f['samples'])
            ticks+=len(f['commands'])
            if not np.isfinite(f['samples']).all() or frames+n!=ticks*FPS//report['hz']:
                raise ValueError(f'Bad physics sampling at {i}')
        san='Final position'
        if i<len(moves):
            row=report["steps"][i]
            if (row['move']!=moves[i].uci() or row['wrong'] or row['fallen'] or
                row['contacts'] or not row['clock']):
                raise ValueError(f'Invalid result {i}')
            san=b.variation_san([moves[i]])
            b.push(moves[i])
        chunks.append(dict(ply=i+1,label=san,frame=frames,start_s=frames/FPS,length=n))
        frames+=n
    if b.fen()!=report['final_observed'] or abs(ticks/report['hz']-report['sim_s'])>1e-5:
        raise ValueError('Final board or duration mismatch')
    return frames,chunks


@contextlib.contextmanager
def encoder(folder, key, size):
    w,h=size
    codec=(['-c:v','libx264','-preset','veryfast','-threads','5','-crf','25','-maxrate','380k','-bufsize','950k']
           if key=='game6' else ['-c:v','h264_nvenc','-preset','p3','-rc','vbr','-cq','21','-b:v','0'])
    args=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
          '-r',str(FPS),'-i','pipe:0','-an',*codec,'-pix_fmt','yuv420p','-g','45',
          '-movflags','+faststart',str(folder/f'{key}.part.mp4')]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        yield proc.stdin
    finally:
        try:
            proc.stdin.close()
        finally:
            if proc.wait()!=0:
                raise RuntimeError('Encoder failed: '+key)


def verify(folder, key, size, total):
    path=folder/f'{key}.part.mp4'
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=width,height,r_frame_rate,nb_frames,duration','-of','json',str(path)]))['streams'][0]
    if (probe['r_frame_rate']!='15/1' or int(probe['nb_frames'])!=total or
         [probe["width"],probe["height"]]!=list(size) or abs(float(probe["duration"])-total/FPS)>.001):
        raise ValueError((key,probe))
    path.replace(folder/f'{key}.mp4')
    return dict(probe,bytes=(folder/f'{key}.mp4').stat().st_size)


def grid(images,title,index,total):
    out=np.full((768,1280,3),(14,20,26),np.uint8)
    for i,key in enumerate(ORDER):
        x,y=i%2*640,i//2*360+48
        w=640 if i<2 else 576
        x+=(640-w)//2
        out[y:y+360,x:x+w]=cv2.resize(images[key], (w,360),interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(out,(x,y),(x+119,y+27),(14,20,26),-1)
        cv2.putText(out,LABEL[i],(x+10,y+19),0,.49,(231,239,243),1,cv2.LINE_AA)
    for x,label,col in [(20,'SORBONNE    /    GAME 06',(185,199,210)),(504,title,(91,232,193)),
                      (1006,'15 FPS     %02d:%02d'%divmod(index//FPS,60),(216,224,232))]:
        cv2.putText(out,label,(x,30),0,.68,col,2,cv2.LINE_AA)
    out[45:48,:int(1280*(index+1)/total)]=(76,198,168)
    return out


def send(pipe, pixels):
    if pixels.dtype!=np.uint8:
        raise TypeError(pixels.dtype)
    buf=memoryview(np.ascontiguousarray(pixels)).cast('B')
    if pipe.write(buf)!=len(buf):
        raise OSError('Incomplete RGB frame')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    root=args.run.resolve()
    start=time.monotonic()
    report=json.loads((root/'report.json').read_text())
    total,chapters=timeline(root,report)
    seed=json.loads(Path(report['seed']).read_text())
    configure()
    cfg=Config(engine='isaac',chess=True,quality='studio',led=True,physics_hz=report['hz'])
    env=SimpleNamespace(cfg=cfg,led=True,quality='studio')
    specs=model.objects(cfg,dict(board=seed['B'],clock=seed['C'],pieces=seed['pieces'],clock_pressed=seed['pressed']))
    out=root/'video'
    out.mkdir(exist_ok=True)
    summary=dict(fps=FPS,frames=total,video_s=total/FPS,chapters=chapters,source=str(root))
    (out/'timeline.json').write_text(json.dumps(summary))
    sizes={k:CALIBRATIONS[k]['size'] for k in ORDER}
    sizes['game6']=(1280,768)
    i=0
    rgb_sec=0.
    with contextlib.ExitStack() as stack:
        renderer=stack.enter_context(contextlib.closing(Renderer(env)))
        renderer.reset(specs)
        pipes={k:stack.enter_context(encoder(out,k,size)) for k,size in sizes.items()}
        pool=stack.enter_context(cf.ThreadPoolExecutor(max_workers=len(pipes)))
        writes=[]
        for j,c in enumerate(chapters):
            with np.load(root/f'trajectory-{j:02}.npz') as data:
                names=data['names'].tolist()
                rows=data['samples']
            poses=model.fk(rows[:,:6],rows[:,6])
            for t,row in enumerate(rows):
                tick=time.monotonic()
                links={k:v[t] for k,v in poses.items()}
                props={k:dict(pose=v) for k,v in zip(names,row[7:].reshape(-1,4,4),strict=True)}
                _,images,_=renderer.capture(links,camera_poses(row[:6]),props)
                rgb_sec+=time.monotonic()-tick
                images['game6']=grid(images,c['label'],i,total)
                for w in writes:w.result()
                writes=[]
                for k,pipe in pipes.items():
                    if images[k].shape[:2]!=tuple(reversed(sizes[k])):raise ValueError(k)
                    # EGL may recycle pixel buffers on the next capture.
                    writes.append(pool.submit(send,pipe,images[k].copy(order='C')))
                i+=1
            wall=time.monotonic()-start
            print(f"{j+1}/{len(chapters)}  {i}/{total} frames  {wall:.1f} s  {i/wall:.2f} fps  ETA {wall*(total-i)/i:.1f} s",flush=True)
        for w in writes:w.result()
    summary['streams']={k:verify(out,k,size,total) for k,size in sizes.items()}
    summary.update(wall_s=time.monotonic()-start,render_s=rgb_sec)
    (out/'verified.json').write_text(json.dumps(summary))
    print('verified',total,summary['wall_s'],rgb_sec)


if __name__=='__main__':main()
