# omr_bridge/truth.py
"""[v11.0] 정답 MusicXML과 견주어 음높이·시작 시각·길이까지 채점한다.

그림을 겹쳐 보는 검사는 '똑같이 그렸는가'만 본다. 음자리표를 잘못 읽으면 그림은 같아도 소리가 다르고, 성부를 잘못 나누면 길이가 다르다.
보이지 않는 음(print-object="no")과 머리 없는 음(<notehead>none)은 세지 않고, 두 성부가 함께 쓰는 같은 음은 하나로 본다."""
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def find_truth(pdf):
    """같은 이름의 정답 파일: PDF 옆, 또는 나란한 musicxml 폴더"""
    p = Path(pdf)
    for d in (p.parent, p.parent / "musicxml", p.parent.parent / "musicxml"):
        for ext in (".musicxml", ".mxl", ".xml"):
            q = d / (p.stem + ext)
            if q.is_file():
                return q
    return None


def _root(src):
    if not isinstance(src, (str, Path)):
        return src
    if str(src).lower().endswith(".mxl"):
        with zipfile.ZipFile(src) as z:
            n = next(n for n in z.namelist() if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF"))
            return ET.fromstring(z.read(n))
    return ET.parse(src).getroot()


def notes(src):
    """[마디마다 {(시작, 음이름, 옥타브, 반음, 길이)}] — 모든 파트를 합쳐서"""
    out = []
    for part in _root(src).findall("part"):
        div = 1
        for i, m in enumerate(part.findall("measure")):
            while len(out) <= i:
                out.append(Counter())
            pos = start = Fraction(0)
            seen = set()
            for c in m:
                if c.tag == "attributes" and c.findtext("divisions"):
                    div = int(c.findtext("divisions"))
                elif c.tag in ("backup", "forward"):
                    d = Fraction(int(c.findtext("duration")), div)
                    pos += -d if c.tag == "backup" else d
                elif c.tag == "note":
                    if c.find("grace") is not None:
                        continue
                    d = Fraction(int(c.findtext("duration") or 0), div)
                    if c.find("chord") is None:
                        start = pos
                        pos += d
                    p = c.find("pitch")
                    if p is None or c.get("print-object") == "no" or c.findtext("notehead") == "none":
                        continue
                    k = (start, p.findtext("step"), int(p.findtext("octave")), int(float(p.findtext("alter") or 0)), d)
                    if k not in seen:                         # 두 성부가 함께 쓰는 같은 음
                        seen.add(k)
                        out[i][k] += 1
    return out


def _say(c, most=40):
    """음 묶음을 짧은 글로: 시작:음이름옥타브/길이"""
    acc = {1: "#", -1: "b", 2: "##", -2: "bb"}
    v = [f"{t[0]}:{t[1]}{acc.get(t[3], '')}{t[2]}/{t[4]}" + (f"x{n}" if n > 1 else "") for t, n in sorted(c.items())]
    return " ".join(v[:most]) + (f" …({len(v)})" if len(v) > most else "")


def _align(a, b):
    """마디 수가 달라도(마디를 나누거나 합쳐 읽음) 내용이 비슷한 마디끼리 짝짓는다 → [(정답 i 또는 None, 우리 j 또는 None)]"""
    A, B = [Counter(k[1:3] for k in q.elements()) for q in a], [Counter(k[1:3] for k in q.elements()) for q in b]

    def sim(x, y):
        n = max(sum(x.values()), sum(y.values()))
        return 1.0 if n == 0 else sum((x & y).values()) / n
    n, m = len(A), len(B)
    if n == m and sum(sim(x, y) for x, y in zip(A, B)) >= 0.8 * n:      # [v11.20] 수가 같아도 하나 빠지고 하나 더 셌으면 짝을 찾는다
        return [(i, i) for i in range(n)]
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            S[i][j] = max(S[i + 1][j], S[i][j + 1], S[i + 1][j + 1] + 0.05 + sim(A[i], B[j]))
    i = j = 0
    out = []
    while i < n or j < m:
        if i < n and j < m and abs(S[i][j] - (S[i + 1][j + 1] + 0.05 + sim(A[i], B[j]))) < 1e-9:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif j >= m or (i < n and S[i + 1][j] >= S[i][j + 1]):
            out.append((i, None))
            i += 1
        else:
            out.append((None, j))
            j += 1
    return out


def grade(truth, ours):
    """{'pitch', 'onset', 'full': 0~100 F1, 'measures': 정답 마디 수, 'perfect': 모두 맞은 마디 수, 'bad': [틀린 마디]}
    pitch = 음높이만, onset = 음높이+시작 시각, full = 음높이+시작 시각+길이"""
    a, b = notes(truth), notes(ours)
    hit = {"pitch": 0, "onset": 0, "full": 0}
    na, nb = sum(sum(q.values()) for q in a), sum(sum(q.values()) for q in b)
    perfect, bad, diff = 0, [], []
    for i, j in _align(a, b):
        x, y = a[i] if i is not None else Counter(), b[j] if j is not None else Counter()
        for k, f in (("pitch", lambda t: t[1:4]), ("onset", lambda t: t[:4]), ("full", lambda t: t)):
            cx, cy = Counter(), Counter()
            for t, v in x.items():
                cx[f(t)] += v
            for t, v in y.items():
                cy[f(t)] += v
            hit[k] += sum((cx & cy).values())
        if i is not None:
            if x == y:
                perfect += 1
            else:
                bad.append((i + 1, None if j is None else j + 1))
                diff.append((i + 1, None if j is None else j + 1, _say(x - y), _say(y - x)))
    f1 = {k: round(200.0 * v / max(1, na + nb), 2) for k, v in hit.items()}
    return {**f1, "notes": na, "ours": nb, "measures": len(a), "perfect": perfect, "bad": bad, "diff": diff}
