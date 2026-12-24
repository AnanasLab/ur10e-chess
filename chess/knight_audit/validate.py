from audit import *
import zipfile,tempfile,subprocess,sys,shutil,re,base64
def check():
    node=shutil.which("node")
    specific=Path('/Applications/ChatGPT.app/Contents/Resources/node')
    if specific.is_file():node=str(specific)
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(D/'method.zip') as ar:
            assert ar.testzip() is None
            ar.extractall(d)
        folder=Path(d)/'chess'/'knight_audit'
        for f in ('experiment.py','variants.py','report.py'):
            subprocess.run([sys.executable,f],cwd=folder,stdout=subprocess.DEVNULL,check=True)
        for f in ('angles.csv','index.html','summary.png'):
            assert (D/f).read_bytes()==(Path(d)/'chess-design'/'knight-audit'/f).read_bytes(),f
        subprocess.run([node,'check.cjs'],cwd=folder,check=True)
    imgs=re.findall('data:image/jpeg;base64,([A-Za-z0-9+/=]+)',(D/'index.html').read_text())
    assert len(imgs)==61
    for img in imgs:
        assert cv.imdecode(np.frombuffer(base64.b64decode(img),np.uint8),1) is not None
    data=list(csv.DictReader((D/'angles.csv').open(encoding='utf-8-sig')))
    assert len(data)==15
    for column in ('axis_error','pre_error','held_error','alt_error','robot_delta'):
        values=abs(np.array([float(t[column]) for t in data]))
        print(column, np.mean(values),np.median(values),np.max(values))
    print('All checks passed')
if __name__=='__main__':check()
