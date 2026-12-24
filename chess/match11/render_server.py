import subprocess, sys, json, base64, pathlib

p = subprocess.Popen(
    [
        "./blender-4.5.3-linux-x64/blender",
        "-b",
        "v2/clean.blend",
        "--python-exit-code",
        "1",
        "-P",
        "variable/v2/render.py",
        "--",
        "-",
        "--gpu",
        "--samples",
        "8",
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
for line in sys.stdin:
    print(line.strip(), file=p.stdin, flush=True)
    for msg in p.stdout:
        if msg.startswith("PHOTO "):
            break
    else:
        raise RuntimeError("renderer stopped")
    print(
        base64.b64encode(
            pathlib.Path(json.loads(line)["output"]).read_bytes()
        ).decode(),
        flush=True,
    )
