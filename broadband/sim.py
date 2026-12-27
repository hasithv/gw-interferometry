from pathlib import Path
import numpy as np, subprocess, tempfile, math, hashlib, os
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

root = Path(__file__).resolve().parent

cache = root / "build" / "cache"
cache.mkdir(exist_ok=True, parents=True)
out = root / "build"
out.mkdir(exist_ok=True)


def kat(a):
    return "\n".join(" ".join(l) for l in a) + "\n"


def mod(a, edits):
    # keys = (component name, column index) or ('mass',mirror)
    b = [l.copy() for l in a]
    todo = dict(edits)
    for l in b:
        for i in range(2, len(l)):
            if l[0] == "attr" and i != 3:
                continue
            k = ("mass", l[1]) if l[0] == "attr" else (l[1], i)
            if k in todo:
                l[i] = str(todo.pop(k))
    assert not todo, todo
    return b


def val(a, k):
    return float(next(l[k[1]] for l in a if l[1] == k[0] and l[0] != "attr"))


def scan(a, mode="gw", n=60, lo=10.0, hi=30.0, extra=""):
    b = [
        l
        for l in a
        if (l[0] != "fsig" or mode == "gw")
        and (l[0] not in ("qhd", "pd0") or mode == "gw")
    ]
    if mode != "gw":
        for l in a:
            if l[0] == "l":
                b.append(
                    [
                        "fsig",
                        l[1] + "sig",
                        l[1],
                        mode,
                        "1",
                        "0",
                        str(math.sqrt(float(l[2])) if mode == "amp" else 1),
                    ]
                )
    fs = [l[1] for l in b if l[0] == "fsig"]
    return kat(b) + extra + f"xaxis {fs[0]} f log {lo} {hi} {n}\ngnuterm no\n"


def run(s):
    h = hashlib.sha256(s.encode()).hexdigest()
    fn = cache / (h + ".out")
    if not fn.exists():
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / "a.kat").write_text(s)
            r = subprocess.run(
                [os.environ.get("KAT", "kat"), "--quiet", "a.kat"],
                cwd=t,
                capture_output=True,
                timeout=60,
            )
            if r.returncode != 0 or not (p / "a.out").exists():
                (cache / (h + ".kat")).write_text(s)
                (cache / (h + ".log")).write_bytes(r.stdout + r.stderr)
                raise ValueError(h, (r.stdout + r.stderr).decode()[-600:])
            os.replace(p / "a.out", fn)
    with fn.open() as fh:
        hdr = fh.readlines()[2].split(",")[1::2]
    x = np.loadtxt(fn, comments="%", ndmin=2)
    assert np.isfinite(x).all()
    return dict(
        f=x[:, 0],
        **{
            l.split()[0]: r
            for l, r in zip(hdr, (x[:, 1::2] + 1j * x[:, 2::2]).T, strict=True)
        },
    )


def resp(d):
    return d["poutf1"] - d["poutf2"]


def sim(a, n=60, lo=10.0, hi=30.0, full=True):
    def calc(m):
        return run(scan(a, m, n, lo, hi))

    g = calc("gw")
    f = g["f"]
    H = resp(g)
    q = np.abs(g["nodeFinalDet"])
    amp = abs(resp(calc("amp"))) * 4e-9 if full else f * 0
    freq = abs(resp(calc("freq"))) * f * 1e-8 if full else f * 0
    noise = np.sqrt(q * q + amp * amp + freq * freq)
    return dict(
        f=f,
        H=H,
        q=q,
        amp=amp,
        freq=freq,
        noise=noise,
        signal=abs(H),
        strain=noise / abs(H),
        dc1=g["poutdc1"].real,
        dc2=g["poutdc2"].real,
    )


def gm(x):
    return np.exp(np.mean(np.log(x)))


def parse(f):
    return [
        l.split()
        for l in f.read_text().splitlines()
        if l.strip() and l.split()[0] not in ["xaxis", "gnuterm", "%"]
    ]
