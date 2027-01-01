# omr_bridge/exact_reader.py
"""[v11.0] 악보 프로그램이 만든 PDF의 음표를 그림이 아니라 PDF에 든 글꼴·도형에서 직접 읽는다.

Audiveris는 그림을 보고 짐작하고, 박자를 넘는다고 여긴 음은 버린다(With still increasing blessings: 2쪽부터 음의 40%). MuseScore 등이 만든 PDF에는
머리·쉼표·꼬리·점·임시표가 표준 번호가 붙은 글자로, 기둥·빔·덧줄이 선과 도형으로 들어 있다. 이것만으로
  머리 → 보표·음높이(덧줄로 어느 보표의 음인지 가린다), 기둥 → 화음, 빔·꼬리·점 → 길이
를 정확히 알 수 있다. 시작 시각은 '같은 자리에 선 음은 같은 때에 울린다'는 조판 규칙으로 푼다: 마디를 왼쪽부터 훑으며 아직 이어지지 않은 음의
끝 시각을 다음 자리의 시각으로 삼고, 막히면 되돌아간다. 마디의 마지막까지 어긋남 없이 풀린 마디만 바꾸고, 아니면 예전 결과를 둔다."""
from fractions import Fraction as F
from score.layout import C_KEY_DIA, c_clef_name

_STEP = "CDEFGAB"
_TOP = {"G": 38, "F": 26, "C": 32, "C1": 36, "C2": 34, "C4": 30}
_HEADS = ("head", "half", "whole", "xhead", "breve", "dia_half", "dia_head")
_REST = {0xE4E2: F(8), 0xE4F3: F(8), 0xE4E3: F(4), 0xE4F4: F(4), 0xE4E4: F(2), 0xE4F5: F(2), 0xE4E5: F(1), 0xE4E6: F(1, 2), 0xE4E7: F(1, 4), 0xE4E8: F(1, 8),
         0xE4E9: F(1, 16)}
_CODE_HEAD = {0xE0A0: "breve", 0xE0A2: "whole", 0xE0A3: "half", 0xE0A4: "head", 0xE0A9: "xhead", 0xE0D8: "dia_half", 0xE0D9: "dia_half", 0xE0DB: "dia_head"}
_FLAG = {0xE240 + i: 8 * 2 ** (i // 2) for i in range(10)}
_ACC = {0xE260: ("flat", -1), 0xE261: ("natural", 0), 0xE262: ("sharp", 1), 0xE263: ("double-sharp", 2), 0xE264: ("flat-flat", -2)}


def _mid(g):
    return float(g["x0"] + g["x1"]) / 2.0, float(g["y0"] + g["y1"]) / 2.0


def usable(glyphs, vec):
    """머리와 기둥이 모두 PDF에서 온 쪽인가"""
    n = sum(1 for g in glyphs or [] if g.get("code") in _CODE_HEAD)
    return bool(vec) and n >= 4 and len(vec.get("vlines") or []) >= 4


class Chord:
    __slots__ = ("heads", "stem", "up", "base", "dots", "beams", "group", "grace", "tup", "on", "x", "sn", "voice", "size", "rest", "trem", "arp")

    def __init__(self, **k):
        for s in self.__slots__:
            setattr(self, s, k.get(s))

    @property
    def dur(self):
        d = self.base * {0: F(1), 1: F(3, 2), 2: F(7, 4), 3: F(15, 8)}[min(3, self.dots or 0)]
        return d * F(self.tup[1], self.tup[0]) if self.tup else d


def _head_staff(x, y, w, grp, ledgers, il, hint=None):
    """머리가 어느 보표의 음인가: 그 보표까지 덧줄이 빠짐없이 이어져 있는 보표"""
    best = None
    for sn, ys in enumerate(grp, 1):
        gap = (ys[4] - ys[0]) / 4.0
        if ys[0] - 0.8 * gap <= y <= ys[4] + 0.8 * gap:
            d, miss = 0.0, 0
        else:
            up = y < ys[0]
            edge = ys[0] if up else ys[4]
            n = int((abs(y - edge) + 0.2 * gap) / gap)
            miss = 0
            for k in range(1, n + 1):
                ly = edge - k * gap if up else edge + k * gap
                if not any(abs(l[2] - ly) < 0.22 * gap and l[0] - 0.3 * gap < x < l[1] + 0.3 * gap for l in ledgers):
                    miss += 1
            d = abs(y - edge) / gap
        c = 100 * miss + d
        if best is None or c < best[0]:
            best = (c, sn)
    return best[1] if best and best[0] < 100 else (min(range(1, len(grp) + 1), key=lambda k: max(grp[k - 1][0] - y, y - grp[k - 1][4], 0)))


def read_system(glyphs, vec, grp, others=()):
    """한 줄(시스템)의 모든 화음·쉼표 → [Chord]. 좌표는 그림 화소. others = 같은 쪽 다른 줄들의 오선(그 줄의 음을 끌어오지 않으려고)"""
    il = (grp[0][4] - grp[0][0]) / 4.0
    top, bot = grp[0][0] - 9 * il, grp[-1][4] + 9 * il
    inside = [g for g in glyphs if top < _mid(g)[1] < bot]
    leds = [l for l in vec["hlines"] if top < l[2] < bot and 0.8 * il < l[1] - l[0] < 4 * il]
    stems = [v for v in vec["vlines"] if top - il < v[1] and v[2] < bot + il and v[2] - v[1] > 1.2 * il]
    beams = [b for b in vec["beams"] if top - il < b[1] < bot + il]
    heads = []
    for g in inside:
        k = _CODE_HEAD.get(g.get("code"))
        if k:
            x, y = _mid(g)
            size = (g["y1"] - g["y0"]) / il
            heads.append({"g": g, "k": k, "x": x, "y": y, "w": g["x1"] - g["x0"], "h": g["y1"] - g["y0"], "size": size, "sn": None, "stems": []})
    if not heads and not any(g.get("code") in _REST for g in inside):
        return []
    std = sorted(h["size"] for h in heads)[len(heads) // 2] if heads else 1.0
    far = [ys for g in others if g is not grp for ys in g]
    if far:
        wide = [l for l in vec["hlines"] if top - 9 * il < l[2] < bot + 9 * il and 0.8 * il < l[1] - l[0] < 4 * il]
        heads = [h for h in heads if _head_staff(h["x"], h["y"], h["w"], list(grp) + far, wide, il) <= len(grp)]
        mine = lambda y: min(max(ys[0] - y, y - ys[4], 0) for ys in grp) <= min(max(ys[0] - y, y - ys[4], 0) for ys in far)
        inside = [g for g in inside if g.get("code") in _CODE_HEAD or mine(_mid(g)[1])]
    for h in heads:
        h["small"] = h["size"] < 0.82 * std
        h["sn"] = _head_staff(h["x"], h["y"], h["w"], grp, leds, il)
    chords = []
    for s in stems:
        x, y0, y1 = s[:3]
        hs = []
        for h in heads:
            if h["k"] in ("whole", "breve"):
                continue
            if h["y"] < y0 - 0.45 * il or h["y"] > y1 + 0.45 * il:
                continue
            tol = 0.16 * il
            r, l = abs(h["g"]["x1"] - x) < tol, abs(h["g"]["x0"] - x) < tol
            if r or l:
                hs.append((h, r))
        if not hs:
            continue
        ys = [h["y"] for h, _r in hs]
        # 기둥의 자유로운 끝이 어느 쪽인가
        free_up, free_dn = min(ys) - y0, y1 - max(ys)
        up = free_up > free_dn
        good = [h for h, r in hs if (r == up)] or [h for h, _r in hs]
        near = max(good, key=lambda h: h["y"]) if up else min(good, key=lambda h: h["y"])
        # 반대쪽 옆의 머리는 2도로 붙은 화음 음일 때만
        keep = [h for h, r in hs if r == up or any(abs(h["y"] - q["y"]) < 0.65 * il for q in good)]
        # 기둥 뿌리는 가장 먼 머리에 붙어 있다: 스쳐 지나는 다른 성부의 머리를 뺀다
        chords.append(Chord(heads=keep, stem=(x, y0, y1), up=up, sn=near["sn"], x=sum(h["x"] for h, r in hs if h in keep and r == up) / max(1, sum(1 for h, r in hs if h in keep and r == up)),
                            grace=near["small"], size=near["size"] / std, dots=0, beams=[]))
        for h in keep:
            h["stems"].append(chords[-1])
    # 한 머리에 기둥이 둘이면 두 성부가 함께 쓰는 음이다 — 그대로 두 화음에 남긴다. 단, 같은 방향 기둥 둘은 가까운 쪽만
    for h in heads:
        same = {}
        for c in list(h["stems"]):
            if c.up in same:
                far = max((c, same[c.up]), key=lambda q: abs(q.x - h["x"]))
                if len(far.heads) > 1:
                    far.heads = [q for q in far.heads if q is not h]
                    h["stems"].remove(far)
            else:
                same[c.up] = c
    # 기둥 없는 머리(온음표 등): 같은 자리에 겹쳐 선 것끼리 한 화음
    lone = sorted((h for h in heads if not h["stems"]), key=lambda h: (h["sn"], h["x"]))
    for h in lone:
        c = next((c for c in chords if c.stem is None and c.sn == h["sn"] and c.heads[0]["k"] == h["k"] and abs(c.x - h["x"]) < 1.05 * h["w"] and c.grace == h["small"]
                  and (abs(c.x - h["x"]) < 0.3 * h["w"] or any(abs(q["y"] - h["y"]) < 0.65 * il for q in c.heads))), None)
        if c:
            c.heads.append(h)
        else:
            chords.append(Chord(heads=[h], stem=None, up=None, sn=h["sn"], x=h["x"], grace=h["small"], size=h["size"] / std, dots=0, beams=[]))
    xs = [c.x for c in chords if c.stem is not None and not c.grace]
    for c in chords:                                         # 2도로 벌어진 온음표 화음: 다른 음과 나란한 쪽이 제자리다
        if c.stem is None and len(c.heads) > 1:
            hx = sorted({h["x"] for h in c.heads})
            near = min(((abs(x - v), x) for x in hx for v in xs), default=(9e9, 0))
            c.x = near[1] if near[0] < 1.3 * il else hx[0]
    # 길이: 머리 모양, 빔, 꼬리
    for c in chords:
        k = c.heads[0]["k"]
        c.base = {"breve": F(8), "whole": F(4), "half": F(2), "dia_half": F(2)}.get(k, F(1))
        if c.stem is None:
            continue
        x, y0, y1 = c.stem
        tip = y0 if c.up else y1
        for b in beams:
            if b[0] - 0.12 * il <= x <= b[2] + 0.12 * il:
                yb = b[1] + (b[3] - b[1]) * (x - b[0]) / max(1.0, b[2] - b[0])
                if y0 - 0.6 * il <= yb <= y1 + 0.6 * il and abs(yb - tip) < 3.6 * il:
                    c.beams.append(b)
        c.beams = _own_beams(c.beams, x, tip, bool(c.up), il)
        n = len(c.beams)
        if n and c.base == 2 and all(any(o is not c for o in h["stems"]) for h in c.heads):
            c.base = F(1)                                    # 2분음표 머리를 짧은 음이 함께 쓴다(반대쪽 기둥의 빔이 제 길이다)
        if n and c.base == 1:
            c.base = F(1, 2 ** n)
        elif c.base == 1:
            f = [g for g in inside if g.get("code") in _FLAG and abs(g["x0"] - x) < 0.35 * il and min(abs(g["y0"] - tip), abs(g["y1"] - tip)) < 1.2 * il
                 and (g["code"] % 2 == 0) == c.up]
            if f:
                c.base = F(4, _FLAG[min(f, key=lambda g: abs(g["x0"] - x))["code"]])
    # [v11.30] 2분음표 화음 가운데 일부 머리만 두 기둥에 걸리게 그려진 경우: 2분음표 성부(빔 없는 기둥)에 나머지 머리를 주고,
    # 빔이 걸린 쪽은 빔의 길이로 읽는다(그대로 두면 빔 첫 음이 2분음표가 되어 마디 전체를 셋잇단으로 풀었다 — Franz Fichtenbaum 31마디)
    for c in chords:
        if c.base == 2 and c.beams and not c.grace and c.heads[0]["k"] == "half":
            o = next((o for h in c.heads for o in h["stems"] if o is not c and o.base == 2 and not o.beams), None)
            if o is not None:
                for h in c.heads:
                    if h not in o.heads:
                        o.heads.append(h)
                        h["stems"].append(o)
                c.base = F(1, 2 ** len(c.beams))
    _tremolos(chords, beams, il)
    # 빔 묶음: 같은 빔에 닿은 화음들
    gid = 0
    for c in sorted((c for c in chords if c.beams), key=lambda c: c.x):
        if c.group is not None:
            continue
        gid += 1
        todo, c.group = [c], gid
        while todo:
            q = todo.pop()
            for o in chords:
                if o.group is None and o.beams and any(b in q.beams for b in o.beams):
                    o.group = gid
                    todo.append(o)
    # 점
    ds = [g for g in inside if g.get("code") == 0xE1E7]
    dotted = set()
    for c in chords:
        cols = set()
        for h in c.heads:
            for g in ds:
                x, y = _mid(g)
                if 0.05 * il < g["x0"] - h["g"]["x1"] < 2.6 * il and abs(y - h["y"]) < 0.62 * il:
                    cols.add(g["x0"])
                    dotted.add(id(g))
        xs = []
        for v in sorted(cols):                               # 세로로 나란한 점은 하나, 옆으로 나란한 점은 겹점
            if not xs or v - xs[-1] > 0.3 * il:
                xs.append(v)
        c.dots = min(3, len(xs))
    for g in ds:                                             # 다른 성부의 점과 겹치지 않으려고 한 칸 비켜 찍힌 점(Le Rêve 10마디)
        if id(g) not in dotted:
            x, y = _mid(g)
            near = [(abs(y - h["y"]), c) for c in chords for h in c.heads if not c.dots and 0.05 * il < g["x0"] - h["g"]["x1"] < 1.2 * il and abs(y - h["y"]) < 1.2 * il
                    and (c.up is None or (y < h["y"]) == bool(c.up))
                    and any(q is not g and abs(q["x0"] - g["x0"]) < 0.3 * il and abs(_mid(q)[1] - y) < 3.2 * il for q in ds)]
            if near:
                min(near, key=lambda t: t[0])[1].dots = 1
    for c in chords:                                         # 두 성부가 함께 쓰는 머리의 점은 긴 쪽의 것이다(점4분음표와 16분음표)
        if c.dots and c.heads and c.stem is not None:
            mates = [o for h in c.heads for o in h["stems"] if o is not c]
            if mates and max(o.base for o in mates) > c.base:
                c.dots = 0
    # 한 자리의 온음표들인데 점이 붙은 것과 안 붙은 것이 섞였으면 두 성부다(점은 같은 칸이나 바로 옆 칸에 찍힌다)
    for c in [c for c in chords if c.stem is None and len(c.heads) > 1 and c.dots]:
        hs = sorted(c.heads, key=lambda h: h["y"])
        ys_ = sorted(_mid(g)[1] for g in ds if 0.05 * il < g["x0"] - max(h["g"]["x1"] for h in hs) < 2.6 * il and hs[0]["y"] - 0.8 * il < _mid(g)[1] < hs[-1]["y"] + 0.8 * il)
        rows = sum(1 for i, v in enumerate(ys_) if i == 0 or v - ys_[i - 1] > 0.3 * il)
        if rows < len(hs):
            free = [h for h in hs if min(abs(v - h["y"]) for v in ys_) > 0.3 * il]        # 줄에 걸친 머리의 점은 반 칸 위아래로 비켜 있다
            free = sorted(free, key=lambda h: -min(abs(v - h["y"]) for v in ys_))[:len(hs) - rows]
            if free and len(free) < len(hs):
                c.heads = [h for h in hs if not any(h is q for q in free)]
                chords.append(Chord(heads=free, stem=None, up=None, sn=c.sn, x=c.x, grace=c.grace, size=c.size, dots=0, beams=[], base=c.base))
    # 쉼표
    for g in inside:
        d = _REST.get(g.get("code"))
        if not d:
            continue
        x, y = _mid(g)
        sn = min(range(1, len(grp) + 1), key=lambda k: max(grp[k - 1][0] - y, y - grp[k - 1][4], 0))
        n = sorted(_mid(q)[0] for q in ds if 0.0 < q["x0"] - g["x1"] < 1.8 * il and abs(_mid(q)[1] - y) < 1.4 * il)
        chords.append(Chord(rest=g, heads=[], sn=sn, x=x, base=d, dots=min(3, len(n)), beams=[], grace=(g["size"] < 0.8 and d <= F(1, 2)), size=1.0))
    return chords


def _own_beams(bs, x, tip, up, il):
    """[v11.20] 기둥에 걸친 빔 가운데 제 것만: 기둥 끝은 맨 바깥 빔에 꼭 닿고, 겹빔은 그 빔과 나란히 고른 간격으로 안쪽에 선다. 두 성부의 빔이
    보표 사이에서 스치듯 지나가면(Im wunderschönen Monat Mai 7마디) 남의 빔까지 세어 16분음표를 64분음표로 읽었다"""
    if len(bs) < 2:
        return bs
    at = lambda b: b[1] + (b[3] - b[1]) * (x - b[0]) / max(1.0, b[2] - b[0])
    slope = lambda b: (b[3] - b[1]) / max(1.0, b[2] - b[0])
    d = sorted(((at(b) - tip) * (1 if up else -1) / il, i, b) for i, b in enumerate(bs))
    first = min(d, key=lambda t: abs(t[0]))
    if abs(first[0]) > 0.3:
        return bs
    out, last = [first[2]], first[0]
    for v, _i, b in d:
        if b is not first[2] and 0.45 < v - last < 1.15 and abs(slope(b) - slope(first[2])) < 0.04:
            out.append(b)
            last = v
    return out


def digits(glyphs, grp, il):
    """잇단음 숫자 [(수, x, y)] — 표준 번호 E880~E889. 이웃한 두 숫자는 두 자리 수"""
    top, bot = grp[0][0] - 12 * il, grp[-1][4] + 12 * il
    from .glyph_sync import tup_digit

    def num(g):
        c = g.get("code") or 0
        return c - 0xE880 if 0xE880 <= c <= 0xE889 else (tup_digit(g["key"]) if not c else None)
    ds = sorted(((num(g), *_mid(g), g) for g in glyphs if num(g) is not None and top < _mid(g)[1] < bot), key=lambda d: d[1])
    out, used = [], set()
    for i, (n, x, y, g) in enumerate(ds):
        if i in used:
            continue
        for j in range(i + 1, len(ds)):
            if (g.get("code") and ds[j][3].get("code")) and ds[j][3]["x0"] - g["x1"] < 0.35 * il and abs(ds[j][2] - y) < 0.3 * il and j not in used:
                n, x, g = n * 10 + ds[j][0], (x + ds[j][1]) / 2.0, ds[j][3]
                used.add(j)
        out.append((n, x, y, 0xE880 <= (g.get("code") or 0) <= 0xE889))
    return [d for d in out if d[0] >= 2]


def _tremolos(chords, beams, il):
    """두 음을 번갈아 떠는 트레몰로: 두 음 사이에 뜬(기둥에 닿지 않거나 흰 머리 사이의) 굵은 빗금. 두 음은 적힌 길이의 절반씩 울린다"""
    held = {id(b) for c in chords for b in c.beams if c.base < 1}
    real = [c for c in chords if c.rest is None and not c.grace and c.base >= F(1, 2)]
    got = {}
    for b in beams:
        if id(b) in held or b[2] - b[0] < 0.6 * il:
            continue
        my = (b[1] + b[3]) / 2.0

        def fits(c):
            ys = [h["y"] for h in c.heads] + (list(c.stem[1:]) if c.stem else [])
            return min(ys) - 1.5 * il < my < max(ys) + 1.5 * il
        at = lambda c: c.stem[0] if c.stem else c.x
        L = [c for c in real if -0.15 * il <= b[0] - at(c) < 1.9 * il and fits(c)]
        R = [c for c in real if -0.15 * il <= at(c) - b[2] < 1.9 * il and fits(c)]
        pair = [(abs(b[0] - at(p)) + abs(at(q) - b[2]), p, q) for p in L for q in R if p is not q and p.base == q.base and p.dots == q.dots and at(q) - at(p) > 1.2 * il
                and not any(o is not p and o is not q and at(p) + 0.3 * il < at(o) < at(q) - 0.3 * il and o.sn == p.sn and o.up == p.up for o in real)]
        if pair:
            _d, p, q = min(pair, key=lambda t: t[0])
            got.setdefault((id(p), id(q)), (p, q, []))[2].append(b)
    for p, q, bs in got.values():
        if p.tup or q.tup:
            continue
        p.tup = q.tup = (2, 1, None, id(p))
        p.trem, q.trem = ("start", len(bs), bs), ("stop", len(bs), bs)
        p.beams = [b for b in p.beams if not any(b is v for v in bs)]
        q.beams = [b for b in q.beams if not any(b is v for v in bs)]


def _tuplets(chords, digits, brackets, il, own=None):
    """숫자(3·5·6·7·9…)가 가리키는 음들: 숫자를 가운데 둔 괄호의 폭, 없으면 숫자가 걸린 빔 묶음"""
    digits = [d for d in digits if own is None or own(d[2])]
    brackets = [b for b in brackets if own is None or own(b[2])]
    for l in brackets:
        if l[3] == "l":
            r = [b for b in brackets if b[3] == "r" and 0.8 * il < b[0] - l[1] < 2.6 * il and abs(b[2] - l[2]) < 2.6 * il]
            if r and not any(l[0] < d[1] < r[0][1] and abs(d[2] - l[2]) < 2 * il for d in digits):
                digits.append((3, (l[1] + r[0][0]) / 2.0, (l[2] + r[0][2]) / 2.0, True))      # 숫자를 못 읽은 괄호
    norm = {3: 2, 5: 4, 6: 4, 7: 4, 9: 8, 2: 3, 4: 3}
    real = [c for c in chords if not c.grace]
    for n, tx, ty, sure in digits:
        cand = []
        lt = [b for b in brackets if b[3] == "l" and b[0] < tx and -0.5 * il < tx - b[1] < 1.6 * il and abs(b[2] - ty) < 1.8 * il]
        rt = [b for b in brackets if b[3] == "r" and b[1] > tx and -0.5 * il < b[0] - tx < 1.6 * il and abs(b[2] - ty) < 1.8 * il]
        br = [min(lt, key=lambda b: tx - b[1]), min(rt, key=lambda b: b[0] - tx)] if lt and rt else []
        rows = {}
        for c in real:
            if c.tup:
                continue
            ys = [h["y"] for h in c.heads] + (list(c.stem[1:]) if c.stem else []) + ([(c.rest["y0"] + c.rest["y1"]) / 2.0] if c.rest else [])
            dy = min(abs(v - ty) for v in ys) / il
            if dy < (7.0 if br else 3.2):
                rows.setdefault((c.sn, c.up if not c.rest else None), []).append((c, dy))
        if br:
            a, b = min(q[0] for q in br), max(q[1] for q in br)
            for (sn, _u), q in rows.items():
                es = [c for (s2, _u2), z in rows.items() if s2 == sn for c, _d in z if a - 0.9 * il < c.x < b + 0.9 * il and (c.rest or c.up == _u or _u is None)]
                es = sorted({id(c): c for c in es}.values(), key=lambda c: c.x)
                near = [d for c, d in q if a - il < c.x < b + il]
                if len(es) > 1 and near:
                    cand.append((min(near), es))
                es = sorted((c for (s2, _u2), z in rows.items() if s2 == sn for c, _d in z if a - 0.9 * il < c.x < b + 0.9 * il), key=lambda c: c.x)
                if len(es) > 1 and near:                       # 기둥 방향이 섞인 잇단음
                    cand.append((min(near) + 0.4, es))
        else:
            for key, q in rows.items():
                for g in {c.group for c, _d in q if c.group is not None}:
                    es = sorted((c for c in real if c.group == g), key=lambda c: c.x)
                    k = len(es)
                    if es and abs((es[0].x + es[-1].x) / 2.0 - tx) < 0.9 * il:
                        cand.append((min(d for c, d in q if c.group == g), es))
                    for w in range(2, n + 1):                 # 긴 빔 안의 일부
                        for i in range(k - w + 1):
                            z = es[i:i + w]
                            if (i, w) != (0, k) and abs((z[0].x + z[-1].x) / 2.0 - tx) < 0.55 * il:
                                cand.append((min(d for c, d in q if c.group == g) + 0.5, z))
            if not cand and sure:                            # 괄호도 빔도 없이 숫자만: 이웃한 음들
                for (sn, u), q in rows.items():
                    es = sorted((c for c, _d in q), key=lambda c: c.x)
                    for w in range(2, n + 1):
                        for i in range(len(es) - w + 1):
                            z = es[i:i + w]
                            if abs((z[0].x + z[-1].x) / 2.0 - tx) < 0.8 * il:
                                cand.append((min(d for _c, d in q) + 1.0, z))
        best = None
        for d, es in cand:
            tot = sum(c.dur for c in es)
            u = min(c.base for c in es)
            for nm in ((norm.get(n, 2),) if n != 7 else (4, 8)):
                span = tot / n
                ok = span.numerator == 1 or span in (F(1), F(2))      # 전체 길이가 '숫자 × 한 음길이'
                sc = d + (0 if ok else 8) + (0 if tot == n * u else 1.0 if sure or br else 9)
                if best is None or sc < best[0]:
                    best = (sc, es, nm)
        if best and best[0] < 8.5:
            t = (n, best[2], (tx, ty), id(best[1][0]))
            for c in best[1]:
                c.tup = t


def _hidden(chords, il):
    """숫자를 생략한 셋잇단일 수 있는 빔 묶음: 길이 합이 짧은 음의 3배수인 것. 둘씩 묶였으면 앞뒤의 같은 길이 쉼표까지"""
    gs, out = {}, []
    for c in chords:
        if c.group is not None and not c.grace and not c.tup:
            gs.setdefault(c.group, []).append(c)
    for g in gs.values():
        g.sort(key=lambda c: c.x)
        u = min(c.base for c in g)
        if sum((c.dur for c in g), F(0)) / u % 3 == 0:
            out.append(g)
        else:
            step = max(q.x - p.x for p, q in zip(g, g[1:])) if len(g) > 1 else 0
            r = [c for c in chords if c.rest is not None and c.sn == g[0].sn and c.base <= max(q.base for q in g) and not c.tup
                 and (0 < g[0].x - c.x < 1.6 * step or 0 < c.x - g[-1].x < 1.6 * step) and (sum((q.dur for q in g), F(0)) + c.dur) / min(u, c.base) % 3 == 0]
            if r:
                out.append(sorted(g + [min(r, key=lambda c: abs(c.x - (g[0].x + g[-1].x) / 2.0))], key=lambda c: c.x))
    return out


def _implied(chords, cap, il):
    """숫자도 빔도 없이 이어지는 셋잇단(♩♩♩가 둘 든 2/2 — So stehn wir, 세 음씩 묶고 점4분음표로 끝나는 4/4 — For Ever Mine).
    한 성부의 길이 합이 적힌 대로면 마디와 다르고, 셋씩 묶어 2/3로 줄이면 꼭 맞을 때만 후보로 낸다. 반환: [묶음 목록]"""
    real = [c for c in chords if not c.grace and c.base < 4]
    sns = sorted({c.sn for c in real})
    out, seen, per, opts, lanes, full_ok = [], set(), {}, {}, [], set()
    for sel in [((sn,), u) for sn in sns for u in (None, True, False)] + [((a, b), None) for a, b in zip(sns, sns[1:]) if b == a + 1]:
        mine = sorted((c for c in real if c.sn in sel[0] and (sel[1] is None or c.rest is not None or c.up is None or bool(c.up) == sel[1])), key=lambda c: c.x)
        cols = []
        for c in mine:
            if cols and c.x - cols[-1][0].x < (0.6 if c.rest or cols[-1][0].rest or c.up == cols[-1][0].up else 1.95) * il:
                cols[-1].append(c)
            else:
                cols.append([c])
        if len(cols) < 2 or any(len({(c.dur, bool(c.tup)) for c in q}) > 1 for q in cols):
            continue                                          # 한 줄로 이어지는 성부가 아니다
        d = [q[0].dur for q in cols]
        tot = sum(d, F(0))
        if tot == cap and sel[1] is None and len(sel[0]) == 1:
            full_ok.add(sel[0][0])
        if tot <= cap:
            continue
        if len(sel[0]) == 1:
            lanes.append(cols)
        for i in range(len(cols)):
            gs, j, left, bad = [], i, tot, False
            while j < len(cols) and left > cap:
                if cols[j][0].tup:                            # 이미 숫자가 있는 잇단음은 건너뛴다
                    j += 1
                    continue
                k, v = j, F(0)
                while k < len(cols) and not cols[k][0].tup and v < 6:
                    v += d[k]
                    k += 1
                    if v in (F(3, 4), F(3, 2), F(3), F(6)) and (cols[k - 1][0].group is None or k == len(cols) or cols[k][0].group != cols[k - 1][0].group or k - j >= 3):
                        break
                if v not in (F(3, 4), F(3, 2), F(3), F(6)):
                    bad = True
                    break
                gs.append([c for q in cols[j:k] for c in q])
                left -= v / 3
                j = k
            if bad or left != cap:
                continue
            key = frozenset(id(c) for g in gs for c in g)
            if key not in seen:
                seen.add(key)
                out.append(gs)
                per.setdefault(sel, gs)
                opts.setdefault(sel, []).append(gs)
    whole = _merge([gs for sel, gs in per.items() if not (len(sel[0]) == 2 and any((sn,) == q[0] for sn in sel[0] for q in per))])
    more = [whole] if len(per) > 1 else []
    # 한 성부가 온통 그런 보표에서는 쉼표를 생략한 다른 성부도 같은 셈이다
    side = []
    for sel, gs in per.items():
        if len(sel[0]) == 1 and sel[1] is not None:
            used = {id(c) for g in whole for c in g}
            rest = sorted((c for c in real if c.sn == sel[0][0] and c.rest is None and not c.tup and id(c) not in used), key=lambda c: c.x)
            v, g = F(0), []
            for c in rest:
                g, v = g + [c], v + c.dur
                if v in (F(3, 4), F(3, 2), F(3), F(6)):
                    side.append(g)
                    g, v = [], F(0)
    if side:
        more.append(_merge([whole, side]))
    # 보표가 통째로 셋잇단인 마디(앞 쉼표를 생략한 성부가 섞여 길이로는 가릴 수 없다 — For Ever Mine 18마디). 길이가 이미 맞는 성부는 그대로 둔다
    def whole_staff(sn, use):
        per = {k: v[min(use, len(v)) - 1] for k, v in opts.items()} if use else {}
        if (sn, None) in {(sel[0][0], sel[1]) for sel in per if len(sel[0]) == 1}:
            return list(per[((sn,), None)])
        if sn in full_ok:                                     # 적힌 길이가 그대로 맞는 보표
            return []
        q = [c for c in real if c.sn == sn and not c.tup]
        gs, rest, turn = [], [c for c in q if c.rest is not None], False
        tots = [sum((c.dur for c in q if c.rest is None and bool(c.up) == u), F(0)) for u in (True, False)]
        x0 = min((c.x for c in real), default=0)
        seq = any(k[0] == (sn,) for k in opts)                # 쉼표까지 치면 마디를 넘는 한 줄 성부
        if not seq and cap in tots and max(tots) <= cap and min((c.x for c in q if c.rest is None and bool(c.up) == (tots[0] == cap)), default=1e9) < x0 + 1.6 * il:
            return []
        for u in (True, False):
            lane = [c for c in q if c.rest is None and bool(c.up) == u]
            if not lane:
                continue
            if ((sn,), u) in per:
                gs = _merge([gs, per[((sn,), u)]])
                turn = True
            elif not seq and (sum((c.dur for c in lane), F(0)) == cap or not turn and sum((c.dur for c in lane + rest), F(0)) == cap):
                continue
            else:
                gs = _merge([gs, [lane]])
                turn = True
        used = {id(c) for g in gs for c in g}
        left = [c for c in rest if id(c) not in used]
        return gs + ([left] if turn and left else [])
    full = []
    for use, g in [(use, g) for use in (1, 0, 2, 3, 4, 5) if use < 2 or any(len(v) >= use for v in opts.values()) for g in [sns] + [[sn] for sn in sns] + ([[a, b] for a, b in zip(sns, sns[1:])] if len(sns) > 2 else [])]:
        w = [q for sn in g for q in whole_staff(sn, use)]
        if w and not any(len(w) == len(o) and {id(c) for q in w for c in q} == {id(c) for q in o for c in q} for o in out + more + full):
            full.append(w)

    def fits(gs):
        """마디를 넘던 성부가 모두 줄어 꼭 맞는가"""
        on = {id(c) for g in gs for c in g}
        return all(sum((q[0].dur * (F(2, 3) if id(q[0]) in on else 1) for q in cols), F(0)) == cap for cols in lanes)
    return sorted(out + more + full, key=lambda gs: not fits(gs))[:24]


def _regroup(chords):
    """보표 하나를 통째로 줄인 것은 풀고 나서 박마다 나눈다"""
    gs = {}
    for c in chords:
        if c.tup and c.tup[2] is None and c.on is not None and c.tup[:2] == (3, 2):
            gs.setdefault(c.tup[3], []).append(c)
    for g in gs.values():
        if sum((c.dur for c in g), F(0)) > 2 and len(g) > 3:
            for c in g:
                w = F(2) if min(q.base for q in g) >= 1 else F(1)
                k = int(c.on // w)
                c.tup = (3, 2, None, hash((c.sn, k, id(g[0]))))


def _merge(sets):
    """음을 함께 쓰는 묶음은 하나로"""
    out = []
    for gs in sets:
        for g in gs:
            hit = [w for w in out if any(c is q for q in w for c in g)]
            new = {id(c): c for w in hit for c in w}
            new.update({id(c): c for c in g})
            out = [w for w in out if not any(w is h for h in hit)] + [sorted(new.values(), key=lambda c: c.x)]
    return out


_FUEL = [0]       # 한 마디를 푸는 데 쓸 수 있는 걸음 수(복잡한 마디 하나가 몇 분씩 붙들지 않게)
BAD = 50          # 이 이상이면 풀지 못한 것


def solve(chords, cap, il):
    """시작 시각을 푼다. 어긋나면 숫자를 생략한 셋잇단(앞에서 쓰던 셋잇단이 이어지는 관습)으로 보아 다시 푼다. 반환: (벌점, 끝 시각) 또는 None"""
    base = {id(c): c.base for c in chords}

    def once(gs, rich=True):
        for g in gs:
            for c in g:
                c.tup = (3, 2, None, id(g[0]))
        r = _solve(chords, cap, il)
        if r[0] >= 1 and rich:                                # 부딪힘을 피해 보표끼리도 어긋난 자리(Demain fera un an 106마디)
            on = [(c.on, c.base) for c in chords]
            for tol in (1.1, 1.7):
                for c in chords:
                    c.base = base[id(c)]
                q = _solve(chords, cap, il, tol)
                if q[0] + 0.9 < r[0]:
                    r, on = (q[0] + 0.9, q[1]), [(c.on, c.base) for c in chords]
            if r[0] >= BAD:                                   # 임시표에 밀려 멀리 비켜 선 성부(Demain fera un an 109마디): 바로 왼쪽 음과 같은 때로 본다
                for c in [c for c in chords if c.rest is None and not c.grace]:
                    p = max((o for o in chords if o is not c and o.rest is None and not o.grace and o.sn == c.sn and o.group != c.group and 0.9 * il < c.x - o.x < 4.2 * il), key=lambda o: o.x, default=None)
                    if p is None or _FUEL[0] <= 0:
                        continue
                    for q_ in chords:
                        q_.base = base[id(q_)]
                    q = _solve(chords, cap, il, 0.55, c)
                    if q[0] + 0.7 < r[0]:
                        r, on = (q[0] + 0.7, q[1]), [(q_.on, q_.base) for q_ in chords]
                        if r[0] < 2:
                            break
            for c, (o, b) in zip(chords, on):
                c.on, c.base = o, b
        if gs and r[0] < BAD:                                 # 한 성부의 음이 다음 음에 못 미쳐 끝나면(사이에 쉼표도 없이) 덜 그럴듯하다
            for sn, u in {(c.sn, c.up) for g in gs for c in g if c.rest is None}:
                L = sorted((c for c in chords if c.sn == sn and not c.grace and c.on is not None and (c.rest is not None or c.up == u)), key=lambda c: c.on)
                for p, q in zip(L, L[1:]):
                    if p.on < q.on and p.on + p.dur != q.on and not (p.rest is not None or q.rest is not None):
                        r = (r[0] + 0.2, r[1])
            # 셋씩 이은 빔을 두고 다른 음만 셋잇단으로 보거나, 한 빔의 일부만 셋잇단으로 보는 것은 어색하다
            on = {id(c) for g in gs for c in g}
            for g in beam3:
                k = sum(id(c) in on for c in g)
                r = (r[0] + (0.0 if k == len(g) else 0.3 if k == 0 else 1.0), r[1])
        out = (r[0] + (0.1 if gs else 0), r[1], [(c.on, c.base, c.tup) for c in chords])
        for g in gs:
            for c in g:
                c.tup = None
        for c in chords:
            c.base = base[id(c)]
        return out
    now = []
    beam3 = {}
    for c in chords:
        if c.group is not None and not c.grace and not c.tup:
            beam3.setdefault(c.group, []).append(c)
    beam3 = [g for g in beam3.values() if len(g) % 3 == 0 and len({c.base for c in g}) == 1 and not any(c.dots for c in g)]
    best = once(now)
    if best[0] >= 0.5:
        hid = _hidden(chords, il)
        sets = [[g for g in hid if g[0].sn == sn] for sn in sorted({g[0].sn for g in hid})]
        sets += [hid] + [[g for g in hid if (g[0].sn, g[0].up) == u] for u in sorted({(g[0].sn, g[0].up) for g in hid}, key=str)] + [[g] for g in hid[:16]]
        imp = _implied(chords, cap, il)
        for _round in range(4):
            top = None
            for t in sets if _round else [hid] + imp + sets:
                w = now + [g for g in t if not any(c in q for q in now for c in g)]
                if len(w) > len(now):
                    r = once(w, t in sets)
                    if r[0] + 0.5 < best[0]:
                        cost = r[0] + 0.005 * sum(len(g) for g in w)      # 같은 값이면 적게 고친 쪽
                        if top is None or cost < top[2]:
                            top = (r, w, cost)
                        if t is hid and r[0] < 0.65:
                            break
            if top is None:
                break
            best, now = top[:2]
            if best[0] < 0.6:
                break
    if best[0] >= BAD:
        for c in chords:
            c.on = None
        return None
    for c, (on, b, t) in zip(chords, best[2]):
        c.on, c.base, c.tup = on, b, t
    _regroup(chords)
    return best[0], best[1]


def _solve(chords, cap, il, tol=0.55, glue=None):
    """반환: (벌점, 끝 시각)"""
    ev = sorted((c for c in chords if not c.grace), key=lambda c: c.x)
    if not ev:
        return 0, cap
    # [v11.30] 트레몰로의 뒤 음은 화면에서 마디 가운데 놓여 다른 보표의 쉼표와 세로로 맞아 보여도 그 시각이 아니다.
    # 앞 음이 두 음 길이를 다 갖는 것으로 풀고, 뒤 음의 시각은 푼 뒤에 정한다
    pairs = []
    for a in ev:
        if a.trem and a.trem[0] == "start":
            b = next((o for o in ev if o.trem and o.trem[0] == "stop" and o.tup and a.tup and o.tup[3] == a.tup[3]), None)
            if b is not None:
                pairs.append((a, b, a.tup))
    for a, b, _t in pairs:
        a.tup = None
    ev = [c for c in ev if not any(c is b for _a, b, _t in pairs)]
    try:
        return _columns(chords, ev, cap, il, tol, glue)
    finally:
        for a, b, t in pairs:
            a.tup = t
            if a.on is not None:
                b.on = a.on + a.dur


def _columns(chords, ev, cap, il, tol, glue):
    x0 = min((c.x for c in ev if not (c.rest is not None and c.base >= 4)), default=None)
    full = [c for c in ev if c.rest is not None and c.base >= 4 and not c.dots and (sum(1 for o in ev if o.sn == c.sn) == 1 or c.base >= cap or (
        x0 is not None and c.x - x0 > 1.5 * il and all(abs(o.x - c.x) > 0.55 * il for o in ev if o.rest is None)))]
    for c in full:                                            # 온마디 쉼표: 가운데 놓이므로 자리로 보지 않는다
        c.on, c.base = F(0), cap
    ev = [c for c in ev if not any(c is f for f in full)]
    if not ev:
        return 0, cap
    # 자리(세로줄): 2도로 비킨 머리·두 성부로 어긋난 머리까지 한 자리로
    def clash(p, c):
        """같은 보표의 두 성부가 부딪혀 옆으로 비켜 선 것인가"""
        if p.sn != c.sn or p.up == c.up or p.rest or c.rest or c.x - p.x >= 1.95 * il:
            return False
        a, b = sorted(h["y"] for h in p.heads), sorted(h["y"] for h in c.heads)
        return min(abs(v - w) for v in a for w in b) < 1.2 * il or (a[0] < b[-1] and b[0] < a[-1])
    over = lambda p, c: p.sn == c.sn and p.rest is None and c.rest is None and c.x - p.x < 1.05 * il * min(p.size or 1, c.size or 1)      # 잇따르는 두 음의 머리는 가로로 겹치지 않는다
    cols = []
    for c in ev:
        if cols and glue is not None and c is glue:
            cols[-1].append(c)
        elif cols and (c.x - cols[-1][-1].x < tol * il or any(clash(p, c) or over(p, c) for p in cols[-1])) and not any(
                p.sn == c.sn and p.rest is None and c.rest is None and p.up == c.up and p.up is not None and abs(p.x - c.x) > 0.9 * il and not over(p, c) for p in cols[-1]):
            cols[-1].append(c)
        else:
            cols.append([c])
    n = len(cols)
    if _FUEL[0] <= 0:
        return 4 * BAD, cap
    best = [None]
    steps = [0]

    def ends_ok(open_, end):
        return all(e <= end for e, _c in open_)

    tg = {}
    for c in ev:
        if c.tup:
            tg.setdefault(c.tup[3], []).append(c)

    def odd():
        """잇단음은 박의 머리에서 시작하고, 잇단음이 아닌 음은 셋으로 나뉜 자리에서 시작하지 않는다"""
        q = 0
        for g in tg.values():
            if g[0].tup[:2] == (2, 1):                        # 트레몰로
                continue
            tot = sum(c.dur for c in g)
            q += min(c.on for c in g) % min(F(1), tot) != 0
        return q + 0.5 * sum(1 for c in ev if not c.tup and c.on.denominator % 3 == 0)

    def go(i, t, open_, gaps):
        """open_: [(끝 시각, 화음)] 아직 다음 음을 만나지 못한 것"""
        steps[0] += 1
        _FUEL[0] -= 1
        if steps[0] > 3000 or _FUEL[0] <= 0 or (best[0] is not None and gaps >= best[0][0]):
            return
        for c in cols[i]:
            c.on = t
            if c.tup is None or c.x > min(q.x for q in tg[c.tup[3]]):
                # 붙어 선 자리지만 실은 다른 때에 울리는 음(점8분+16분과 셋잇단이 맞물린 곳): 제 성부의 앞 음이 끝나는 때를 따른다
                mine = [z[0] for z in open_ if z[1].sn == c.sn and (z[1].up is None or c.up is None or z[1].up == c.up)]
                if mine and t not in mine:
                    u = min(mine, key=lambda v: abs(v - t))
                    if len(cols[i]) > 1 and 0 < abs(u - t) < (F(1, 2) if min(abs(c.x - q.x) for q in cols[i] if q is not c) > 0.9 * il else F(1, 4)):
                        c.on = u
        now = [z for z in open_ if not any(c.on != t and z[0] == c.on and z[1].sn == c.sn for c in cols[i])] + [(c.on + c.dur, c) for c in cols[i]]
        # 이 자리에서 시작한 음들은, 끝이 정확히 t인 앞 음들을 잇는다
        left = [z for z in now if z[0] > t]
        if i == n - 1:
            end = max(z[0] for z in now)
            g = gaps + odd() + (0 if end == cap else 5 if end < cap else BAD + 10 * float(end - cap)) + sum(1 for z in left if z[0] < cap)
            if best[0] is None or g < best[0][0]:
                best[0] = (g, [c.on for q in cols for c in q], end)
            return
        opts = sorted({z[0] for z in left if z[0] < cap})
        if not opts:                                          # 마디가 다 찼는데 음이 남았다
            g = gaps + BAD + 5 * (n - 1 - i)
            if best[0] is None or g < best[0][0]:
                best[0] = (g, [c.on for q in cols for c in q], cap)
            return
        for k, u in enumerate(opts):
            lost = sum(1 for z in left if z[0] < u)            # 다음 음 없이 끝난 성부(뒤의 쉼표를 적지 않음)
            go(i + 1, u, [z for z in left if z[0] >= u], gaps + lost)
        # 어느 음의 끝도 아닌 자리(앞 쉼표를 적지 않은 성부)는 없다고 본다
    go(0, F(0), [], 0)
    if best[0] is None:
        return 4 * BAD, cap
    for c, t in zip([c for q in cols for c in q], best[0][1]):
        c.on = t
    return best[0][0], best[0][2]


def voices(chords):
    """보표마다 성부 번호를 매긴다: 끝 시각이 맞고 기둥 방향(또는 빔 묶음)이 같은 음끼리"""
    gs = {}
    for c in chords:
        if c.group is not None and not c.grace:
            gs.setdefault(c.group, []).append(c)
    home = {}
    for g, cs in gs.items():
        sns = [c.sn for c in cs]
        home[g] = max(set(sns), key=lambda s: (sns.count(s), -s))
    lanes = {}                                               # 보표 → [[끝, 방향, 성부 번호]]
    out = {}
    for c in sorted((c for c in chords if not c.grace), key=lambda c: (c.on, c.sn, -(c.dur))):
        sn = home.get(c.group, c.sn)
        L = lanes.setdefault(sn, [])
        q = None
        if c.group is not None:
            # [v11.30] 같은 빔이라도 아직 울리는 줄에는 잇지 않는다(2분음표 머리와 8분 빔이 한 자리에 겹친 두 성부)
            q = next((l for l in L if l[3] == c.group and l[0] <= c.on), None)
        if q is None:
            free = [l for l in L if l[0] <= c.on]
            if free:
                q = min(free, key=lambda l: (0 if l[0] == c.on else 1, 0 if c.up is None or l[1] is None or l[1] == c.up else 1, c.on - l[0], l[2]))
                if q[0] != c.on and c.up is not None and q[1] is not None and q[1] != c.up:
                    q = None if len(L) < 4 else q
        if q is None:
            q = [F(0), c.up, len(L) + 1, None]
            L.append(q)
        q[0] = c.on + c.dur
        q[1] = c.up if c.up is not None else q[1]
        q[3] = c.group
        c.voice = (sn, q[2])
        out.setdefault((sn, q[2]), []).append(c)
    return out


def barlines(vec, grp, heads_x=()):
    """한 줄의 마디선 x: 모든 보표의 첫 줄부터 끝 줄까지 꼭 맞게 그은 세로선(기둥은 보표마다 끝이 다르다). 겹줄은 가장 오른쪽 하나"""
    il = (grp[0][4] - grp[0][0]) / 4.0
    xs = []
    edge = [y for ys in grp for y in (ys[0], ys[4])]
    fit = lambda y: any(abs(y - e) < 0.3 * il for e in edge)
    tight = [v for v in vec["vlines"] if fit(v[1]) and fit(v[2])]      # [v11.20] 보표마다 세로로 긴 화음 기둥이 우연히 한 줄로 선 자리(Wehmut 13마디)는 끝이 오선에 맞지 않는다
    for x, y0, y1, w in tight:
        if all(any(abs(v[0] - x) < 0.3 * il and v[1] < ys[0] + 0.25 * il and v[2] > ys[4] - 0.25 * il for v in tight) for ys in grp) \
                and any(y0 < ys[0] + 0.25 * il and y0 > ys[0] - 0.25 * il for ys in grp):
            xs.append(x)
    out = []
    for x in sorted(set(round(v, 1) for v in xs)):
        if out and x - out[-1] < 1.2 * il:
            out[-1] = x
        else:
            out.append(x)
    return out


def owner(grp, others, il):
    """y가 이 줄의 것인가(다른 줄의 오선보다 가까운가)"""
    far = [ys for g in others if g is not grp for ys in g]
    d = lambda y, L: min((max(ys[0] - y, y - ys[4], 0) for ys in L), default=1e9)
    return lambda y: d(y, grp) <= d(y, far) and d(y, grp) < 12 * il


# ───────────────────────── 모델에 넣기 ─────────────────────────
_CLEF = {0xE050: "G", 0xE052: "G", 0xE053: "G", 0xE062: "F", 0xE064: "F", 0xE05C: "C"}
_BASE = {F(8): 1, F(4): 1, F(2): 2, F(1): 4, F(1, 2): 8, F(1, 4): 16, F(1, 8): 32}


def _clefs(glyphs, grp, own, il):
    """{보표: [(x, 종류, 작은가)]}"""
    out = {}
    for g in glyphs:
        k = _CLEF.get(g.get("code"))
        x, y = _mid(g)
        if k and own(y):
            sn = min(range(1, len(grp) + 1), key=lambda j: abs(y - (grp[j - 1][0] + grp[j - 1][4]) / 2.0))
            ys = grp[sn - 1]
            if ys[0] - 0.8 * il < y < ys[4] + 0.8 * il:       # 오선 밖에 따로 찍은 음자리표(덧줄 음 하나만을 위한 것)는 보표를 바꾸지 않는다
                if k == "C":                                  # [v11.30] 걸린 줄이 이름을 정한다
                    k = c_clef_name(y, ys)
                out.setdefault(sn, []).append((x, k, g))
    for v in out.values():
        v.sort(key=lambda t: t[0])
    return out


def _nominal(score, m):
    ts = (score.beats, score.beat_type)
    for q in sorted(score.measures, key=lambda q: q.number):
        if q.number <= m.number and getattr(q, "time_sig_change", None):
            ts = q.time_sig_change
    return F(ts[0] * 4, ts[1])


def read(score, staff_groups):
    """줄마다 읽고 마디마다 시각을 푼다 → score._exact = {마디 번호: {...}}. 음은 아직 바꾸지 않는다."""
    gl, vec = getattr(score, "_glyphs", None), getattr(score, "_vectors", None)
    out = {}
    score._exact = out
    if not usable(gl, vec):
        return out
    allg = list((staff_groups or {}).values())
    for sid, grp in (staff_groups or {}).items():
        ms = sorted((m for m in score.measures if m.system == sid and getattr(m, "_src_bounds", None)), key=lambda m: m.number)
        if not ms or not grp:
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        own = owner(grp, allg, il)
        chords = read_system(gl, vec, grp, allg)
        _tuplets(chords, digits(gl, grp, il), vec["tupb"], il, own)
        bars = barlines(vec, grp)
        cl = _clefs(gl, grp, own, il)
        for i, m in enumerate(ms):
            a, b = m._src_bounds[0], m._src_bounds[1]
            cs = [c for c in chords if (i == 0 or a - 0.3 * il < c.x) and c.x < b]      # 줄의 첫 마디는 머리 기호 바로 뒤의 음까지
            # 마디 경계가 PDF의 세로선과 맞는 마디만 믿는다
            sure = any(abs(x - b) < 1.6 * il for x in bars) and (i == 0 or any(abs(x - a) < 1.6 * il for x in bars)) and not any(a + 2.5 * il < x < b - 1.6 * il for x in bars)
            out[m.number] = {"m": m, "chords": cs, "il": il, "grp": grp, "sure": sure, "clefs": cl, "res": None}
    ns = sorted(out)
    # 마디 길이: 적힌 박자로 풀고, 안 맞으면 음이 스스로 말하는 길이로
    free = {}
    for n in ns:
        r = out[n]
        m, cs, il = r["m"], r["chords"], r["il"]
        r["cap"], r["caps"] = _nominal(score, m), None
        r["nom"] = r["cap"]
        _FUEL[0] = 60000
        r["b0"] = {id(c): (c.base, c.tup) for c in cs}
        want = (getattr(score, "_staff_meter", None) or {}).get(n)
        if want and r["sure"] and any(c.rest is None for c in cs) and _by_meter(score, r, want):
            continue
        if any(c.rest is None and not c.grace for c in cs) and r["sure"]:
            r["res"] = solve(cs, r["cap"], il)
            r["state"] = [(c.on, c.base, c.tup) for c in cs]
        if r["res"] is None or r["res"][0] >= 1 or r["res"][1] != r["cap"]:
            free[n] = _free(cs, il, r["cap"]) if r["sure"] else None
            _FUEL[0] = 60000
            if r["sure"] and (r["res"] is None or r["res"][0] >= 1):
                _by_part(score, r)
                if r["caps"]:
                    free[n] = None
        elif _short_part(score, r):
            _by_part(score, r)
    # 박자표를 잘못 안 줄(4/2를 2/2로): 여러 마디가 같은 다른 길이를 말하면 그 길이가 박자다
    for n in ns:
        f = free.get(n)
        if f:
            near = [free[k][1] for k in ns if abs(k - n) <= 12 and free.get(k)]
            good = sum(1 for k in ns if abs(k - n) <= 12 and out[k]["res"] and out[k]["res"][0] < 1 and out[k]["cap"] == out[k]["res"][1] == out[n]["cap"])
            r = out[n]
            if near.count(f[1]) >= max(2, good) or r["res"] is None or f[0] + 2 < r["res"][0]:
                r["res"], r["cap"], r["state"], r["free"] = (f[0], f[1]), f[1], f[2], True
    return out


def _short_part(score, r):
    """보표 하나짜리 악기의 한 성부가 쉼표도 없이 모자란가(다른 악기와 나란히 선 자리만 맞고 길이는 다르다)"""
    parts = (getattr(score, "staff_parts", None) or {}).get(r["m"].system) or []
    for sn in range(1, len(r["grp"]) + 1):
        if sn - 1 < len(parts) and parts.count(parts[sn - 1]) == 1:
            q = [c for c in r["chords"] if c.sn == sn and not c.grace]
            if q and len({c.up for c in q if c.rest is None and c.up is not None and any(o is not c and abs(o.x - c.x) < 1.5 * r["il"] for o in q)}) == 0 \
                    and any(c.rest is None for c in q) and sum((c.dur for c in q), F(0)) != r["cap"]:
                return True
    return False


_KEY_ROWS = {"sharp": (0, 3, -1, 2, 5, 1, 4), "flat": (4, 1, 5, 2, 6, 3, 7)}      # 높은음자리표의 첫째 줄에서 아래로 몇 칸(반 칸 단위)


def _key_run(acc, ys, il, clef, x0, first_gap, x_end):
    """x0 바로 오른쪽에 조표가 있으면 (조, 끝 x), 없으면 None. 조표는 자리(F C G D…)가 정해져 있어 임시표와 헷갈리지 않는다"""
    run, x = [], x0
    for g in acc:
        if g["x0"] < x0 or not ys[0] - 2.5 * il < _mid(g)[1] < ys[4] + 2.5 * il:
            continue
        lim = first_gap if not run else 1.6 * il if (run[-1]["code"] == 0xE261) != (g["code"] == 0xE261) else 0.9 * il
        if g["x0"] - x > lim or g["x1"] > x_end:
            break
        run.append(g)
        x = g["x1"]
    if not run:
        return None
    off = {"G": 0, "F": 2, "C": 1}.get(clef, 0)
    rows = {k: tuple(_TOP[clef] - d for d in v) for k, v in C_KEY_DIA[clef].items()} if clef in C_KEY_DIA else _KEY_ROWS

    def row(g):
        y = _mid(g)[1] if g["code"] != 0xE260 else g["y1"] - 0.55 * il
        return (y - ys[0]) / (il / 2.0) - off
    nat = [g for g in run if g["code"] == 0xE261]
    rest = [g for g in run if g["code"] != 0xE261]
    if run not in (nat + rest, rest + nat) or len({g["code"] for g in rest}) > 1:
        return None
    if rest and nat and run == rest + nat:                    # 남는 것을 먼저, 없어지는 것을 뒤에 적는 방식(♯ ♮♮♮)
        kind = "sharp" if rest[0]["code"] == 0xE262 else "flat"
        if not all(any(abs(row(g) - v) < 0.75 for v in rows[kind][len(rest):]) for g in nat):
            return None
    ok = lambda gs, kind: all(i < 7 and abs(row(g) - rows[kind][i]) < 0.75 for i, g in enumerate(gs))
    if rest and not ok(rest, "sharp" if rest[0]["code"] == 0xE262 else "flat"):
        return None
    if not rest and not (ok(nat, "sharp") or ok(nat, "flat")):
        return None
    k = len(rest) if rest and rest[0]["code"] == 0xE262 else -len(rest)
    return (k, x, nat) if rest and nat and run == rest + nat else (k, x)


def keys(score, staff_groups):
    """조표를 글꼴에서 그대로 읽어 줄 머리·마디 머리마다 맞춘다. 모든 보표가 같은 조를 말할 때만 믿는다. 반환: 바꾼 마디 수"""
    gl = getattr(score, "_glyphs", None)
    ex = getattr(score, "_exact", None) or {}
    if not ex:
        return 0
    acc = sorted((g for g in gl if g.get("code") in (0xE260, 0xE261, 0xE262)), key=lambda g: g["x0"])
    n, now, was = 0, None, None
    ms = sorted(score.measures, key=lambda m: m.number)
    old = {m.number: score.key_at(m.number) for m in ms}
    for i, m in enumerate(ms):
        r = ex.get(m.number)
        if not r or r["m"] is not m:
            return n                                          # 읽지 못한 줄이 섞인 쪽은 손대지 않는다
        grp, il, val = r["grp"], r["il"], []
        a, b = m._src_bounds[0], m._src_bounds[1]
        lead = i == 0 or ms[i - 1].system != m.system
        for sn, ys in enumerate(grp, 1):
            cl = [c for c in r["clefs"].get(sn, []) if c[0] < (b if lead else a + 1.0 * il)]
            heads = [min(h["g"]["x0"] for h in c.heads) for c in r["chords"] if c.heads and c.sn == sn]
            xe = min(heads, default=1e9)
            if lead:
                if not cl:
                    return n
                v = _key_run(acc, ys, il, cl[0][1], cl[0][2]["x1"] - 0.1 * il, 2.2 * il, xe)
                val.append(v[0] if v else 0)
                r.setdefault("head_end", {})[sn] = v[1] if v else cl[0][2]["x1"]
            else:
                v = _key_run(acc, ys, il, cl[-1][1] if cl else "G", a, 2.2 * il, xe)
                if v and v[0] and len(v) > 2:
                    r.setdefault("tail_nat", []).extend(v[2])
                val.append(v[0] if v and not (len(grp) == 1 and abs(v[0]) < 2) else None)
        k = val[0] if len(set(val)) == 1 else None
        if k is None:
            k = now if now is not None else old[m.number]
        if i == 0:
            if score.fifths != k:
                score.fifths = k
                n += 1
            m.key_change = None
        else:
            want = k if k != now else None
            if want is not None:                              # 새 조표 뒤에 찍은 제자리표는 원본 모양 그대로
                from .glyph_symbols import _figure
                for g in r.get("tail_nat") or []:
                    _figure(score, g, staff_groups)
            if m.key_change != want:
                m.key_change = want
                n += 1
        now = k
    return n


def meters(score, staff_groups, carry=None):
    """박자표를 글꼴에서 그대로: 어느 보표에 무엇이 찍혔는지까지. 보표마다 다르면 악기마다 제 박자로 센다. 이 쪽에 처음 나오는 박자표보다
    앞의 마디는 앞쪽에서 이어진 박자다. score._staff_ts_end에 끝의 상태를 남긴다."""
    from .pdf_glyphs import time_signatures
    gl = getattr(score, "_glyphs", None)
    ms = sorted(score.measures, key=lambda m: m.number)
    score._staff_meter, score._staff_ts_end = {}, None
    if not usable(gl, getattr(score, "_vectors", None)) or not ms:
        return
    at, tail, both = {}, {}, {}
    score._tail_meter = None
    for sid, grp in (staff_groups or {}).items():
        il = (grp[0][4] - grp[0][0]) / 4.0
        line = [m for m in ms if m.system == sid and getattr(m, "_src_bounds", None)]
        for sn, ys in enumerate(grp, 1):
            sg = time_signatures(gl, [ys])
            sg += [{"beats": 4 if g["code"] == 0xE08A else 2, "beat_type": 4 if g["code"] == 0xE08A else 2, "symbol": "common" if g["code"] == 0xE08A else "cut", "x0": g["x0"], "x1": g["x1"]}
                   for g in gl if g.get("code") in (0xE08A, 0xE08B) and abs(_mid(g)[1] - ys[2]) < 0.6 * il and not any(abs(g["x0"] - q["x0"]) < 2 * il for q in sg)]
            # [v11.20] C(4/4)와 12/8을 나란히 찍은 악보(For Ever Mine): 음은 C로 적고 셋잇단으로 읽는다. 둘 다 그대로 그린다
            for s in sg:
                if not s.get("symbol") and s["beats"] % 3 == 0 and s["beat_type"] == 8:
                    c = [g for g in gl if g.get("code") in (0xE08A, 0xE08B) and abs(_mid(g)[1] - ys[2]) < 2.6 * il and abs(_mid(g)[0] - (s["x0"] + s["x1"]) / 2.0) < 4.5 * il]
                    n = {0xE08A: (4, 4), 0xE08B: (2, 2)}[c[0]["code"]] if c else None
                    if n and F(s["beats"], 8) == F(3, 2) * F(*n):
                        s["both"], s["beats"], s["beat_type"] = ((s["beats"], 8, None), c[0]), *n
            sg = [s for s in sg if not (s.get("symbol") and any(q.get("both") for q in sg))]
            for s in sg:
                x = (s["x0"] + s["x1"]) / 2.0
                m = next((m for i, m in enumerate(line) if (i == 0 or m._src_bounds[0] - 0.3 * il < x) and x < m._src_bounds[1]), None)
                if m is None or (m is line[-1] and not any(e.src_bbox and e.src_bbox[0] > s["x1"] for e in m.elements)):
                    if line:                                  # 줄 끝의 예고: 다음 줄 머리에 다시 찍지 않는 악보도 있다
                        tail.setdefault(line[-1].number, {})[sn] = (s["beats"], s["beat_type"])
                    continue
                at.setdefault(m.number, {}).setdefault(sn, (s["beats"], s["beat_type"], s.get("symbol")))
                if s.get("both"):
                    both[m.number] = s["both"][0]
                    from .glyph_symbols import _figure
                    _figure(score, s["both"][1], staff_groups)
    start = getattr(carry, "staff", None)
    cur = tuple(carry[:2]) if carry and carry[0] and carry[1] else (score.beats, score.beat_type)
    state = dict(start) if start else None                    # {보표: (분자, 분모)} — 보표마다 다를 때만
    hidden = set()
    for i, m in enumerate(ms):
        got = at.get(m.number)
        m.staff_ts = None
        if got:
            n = len((staff_groups or {}).get(m.system) or [])
            vals = {v[:2] for v in got.values()}
            if len(got) == n and len(vals) == 1:
                new, state = next(iter(vals)), None
            else:
                base = state or {sn: cur for sn in range(1, n + 1)}
                state = {sn: got[sn][:2] if sn in got else base.get(sn, cur) for sn in range(1, n + 1)}
                m.staff_ts = {sn: v[:2] for sn, v in got.items()}
                new = got[min(got)][:2]
                if len(set(state.values())) == 1:
                    state = None
            sym = got[min(got)][2]
            m.ts_printed = (both.get(m.number) or (*new, sym)) if m.number not in hidden else None
            if m.number in hidden:
                m.staff_ts = {}                                # 값만 바뀌고 찍히지는 않는다
            if i == 0:
                score.beats, score.beat_type, score.time_sig_known, m.time_sig_change = new[0], new[1], True, None
            else:
                m.time_sig_change = new if new != cur else None
            cur = new
        elif at or carry:
            if i == 0:
                score.beats, score.beat_type, score.time_sig_known = cur[0], cur[1], True
            m.time_sig_change = None
            if at:
                m.ts_printed = None
        t = tail.get(m.number)
        if t and len(t) == len((staff_groups or {}).get(m.system) or []) and len(set(t.values())) == 1:
            v, nx = next(iter(t.values())), ms[i + 1] if i + 1 < len(ms) else None
            if nx is None:
                score._tail_meter = v
            elif nx.number not in at:
                at[nx.number] = {sn: (*v, None) for sn in range(1, len((staff_groups or {}).get(nx.system) or []) + 1)}
                hidden.add(nx.number)
        if state:
            score._staff_meter[m.number] = {sn: F(v[0] * 4, v[1]) for sn, v in state.items()}
    score._staff_ts_end = state


def _by_meter(score, r, want):
    """보표마다 적힌 박자를 아는 마디: 악기별로 제 박자로 푼다"""
    m, cs, il = r["m"], r["chords"], r["il"]
    parts = (getattr(score, "staff_parts", None) or {}).get(m.system) or []
    by = {}
    for c in cs:
        by.setdefault(parts[c.sn - 1] if c.sn - 1 < len(parts) else c.sn, []).append(c)
    st, pen = {}, 0
    for q in by.values():
        cap = want.get(q[0].sn, r["cap"])
        v = solve(q, cap, il)
        if v is None or v[1] != cap:
            return False
        pen = max(pen, v[0])
        st.update({id(c): (c.on, c.base, c.tup) for c in q})
    r["caps"], r["cap"] = dict(want), max(want.values())
    r["res"], r["state"] = (pen, r["cap"]), [st[id(c)] for c in cs]
    return True


def _by_part(score, r):
    """악기마다 박자가 다른 마디(노래 2/4 · 피아노 6/8 — Clair de lune 36마디): 악기별로 따로 풀어 저마다 꼭 맞으면 그렇게 둔다"""
    m, cs, il, cap = r["m"], r["chords"], r["il"], r["cap"]
    parts = (getattr(score, "staff_parts", None) or {}).get(m.system) or []
    by = {}
    for c in cs:
        by.setdefault(parts[c.sn - 1] if c.sn - 1 < len(parts) else c.sn, []).append(c)
    if len(by) < 2:
        return
    old = [(c.on, c.base, c.tup) for c in cs]
    if r.get("state"):
        for c, (on, b, t) in zip(cs, r["state"]):
            c.on, c.base, c.tup = on, r["b0"][id(c)][0], r["b0"][id(c)][1]
    st, caps, pen = {}, {}, 0
    for p, q in by.items():
        if all(c.rest is not None and c.base >= 4 or c.grace for c in q):
            caps[p] = None
            continue
        v = solve(q, cap, il)
        best = (v[0], v[1], [(c.on, c.base, c.tup) for c in q]) if v and v[0] < 1 and v[1] == cap else None
        if best is None:
            for c in q:
                c.base, c.tup = r["b0"][id(c)]
            best = _free(q, il, cap)
        if best is None or best[0] >= 1:
            for c, (on, b, t) in zip(cs, old):
                c.on, c.base, c.tup = on, b, t
            return
        caps[p], pen = best[1], max(pen, best[0])
        st.update({id(c): s for c, s in zip(q, best[2])})
    if len({v for v in caps.values() if v}) < 2 or r["nom"] not in caps.values():      # 한 악기는 적힌 박자 그대로여야 한다
        for c, (on, b, t) in zip(cs, old):
            c.on, c.base, c.tup = on, b, t
        return
    top = max(v for v in caps.values() if v)
    r["caps"] = {sn: (caps.get(parts[sn - 1]) or top) for sn in range(1, len(r["grp"]) + 1) if sn - 1 < len(parts)}
    r["res"], r["cap"] = (pen, top), top
    r["state"] = [st.get(id(c), (F(0), r["caps"].get(c.sn, top), None)) for c in cs]
    for c, (on, b, t) in zip(cs, r["state"]):
        c.on, c.base, c.tup = on, b, t


def _free(cs, il, cap):
    """적힌 박자를 모른다고 보고, 모든 성부가 함께 끝나는 길이를 찾는다 → (벌점, 길이, 상태)"""
    base = [(c.base, c.tup) for c in cs]
    tot = {}
    for c in cs:
        if not c.grace and not (c.rest is not None and c.base >= 4):
            tot[(c.sn, c.up)] = tot.get((c.sn, c.up), F(0)) + c.dur
    whole = {}
    for (sn, _u), v in tot.items():
        whole[sn] = whole.get(sn, F(0)) + v
    cands = sorted({F(k, 2) for k in range(1, 25)} & ({F(round(v * 2), 2) for v in whole.values()} | {F(round(v * 2), 2) for v in tot.values()} | {F(round((a + b) * 2), 2) for a in tot.values() for b in tot.values()}))
    best = None
    for v in cands:
        if v == cap:
            continue
        for c, (b, t) in zip(cs, base):
            c.base, c.tup = b, t
        q = solve(cs, v, il)
        if q and q[1] == v and q[0] < 1.6 and (best is None or q[0] < best[0]):
            best = (q[0], v, [(c.on, c.base, c.tup) for c in cs])
    for c, (b, t) in zip(cs, base):
        c.base, c.tup = b, t
    return best


def apply(score, staff_groups):
    """풀린 마디의 음·쉼표를 읽은 대로 바꾼다(이미 있는 음은 그 자리의 것을 그대로 쓰므로 가사·이음줄이 남는다). 반환: 바꾼 마디 번호들"""
    from score.model import _alter_map
    done = []
    ex = getattr(score, "_exact", None) or {}
    bg = max([e.beam_group for q in score.measures for e in q.elements if e.beam_group is not None] + [0]) + 1
    cg = max([e.chord_group for q in score.measures for e in q.elements if e.chord_group is not None] + [0]) + 1
    for n in sorted(ex):
        r = ex[n]
        m = next((q for q in score.measures if q is r["m"]), None)
        if m is None or r["res"] is None or r["res"][0] >= 4:
            continue
        cs = r["chords"]
        for c, (on, b, t) in zip(cs, r["state"]):
            c.on, c.base, c.tup = on, b, t
        full = {id(c) for c in cs if c.rest is not None and c.base == ((r["caps"] or {}).get(c.sn) or r["cap"]) and c.rest.get("code") in (0xE4E2, 0xE4E3, 0xE4F3, 0xE4F4)}
        if any((c.base not in _BASE and id(c) not in full) or (c.dots or 0) > 2 for c in cs):
            continue
        bg, cg = _put(score, m, r, bg, cg, full, _alter_map(score.key_at(m.number)))
        for c in cs:                                          # 트레몰로 빗금은 원본 도형 그대로
            if c.trem and c.trem[0] == "start":
                from .glyph_symbols import _figure
                for x0, y0, x1, y1, th in c.trem[2]:
                    t = min(y0, y1) - th / 2.0
                    _figure(score, {"x0": x0, "x1": x1, "y0": t, "y1": max(y0, y1) + th / 2.0,
                                    "poly": [[(0.0, y0 - th / 2.0 - t), (x1 - x0, y1 - th / 2.0 - t), (x1 - x0, y1 + th / 2.0 - t), (0.0, y0 + th / 2.0 - t)]]}, staff_groups)
        done.append(m.number)
    score.arcs[:] = [a for a in score.arcs if a.start is not a.stop]
    # 줄 가운데의 음자리표는 그 오른쪽 첫 음에 단다(마디선 바로 앞에 찍힌 것은 다음 마디 첫 음에)
    seen = set()
    for n in sorted(ex):
        m, r = ex[n]["m"], ex[n]
        if m.system in seen:
            continue
        seen.add(m.system)
        cx = lambda e: e.src_bbox[0] + e.src_bbox[2] / 2.0
        for sn, L in r["clefs"].items():
            es = sorted((e for q in score.measures if q.system == m.system and q.number in done for e in q.elements if e.staff_no == sn and e.src_bbox), key=cx)
            now = L[0][1]
            for x, k, _g in L[1:]:
                t = next((e for e in es if cx(e) > x), None)
                if t is not None and k != now:
                    t.clef_change, t.clef_x = k, x
                now = k
    if done:
        _accidentals(score, set(done))
    _alters(score, set(done))
    return done


_KEEP = ("kind", "duration_base", "dotted", "double_dot", "in_triplet", "tup_actual", "tup_normal", "tup_gid", "tup_src", "tup_hide", "voice_no", "staff_no", "home", "chord_group", "beam_group",
         "is_grace", "breve", "exact_rest", "exact_on", "trem2", "src_stem", "src_beams", "stem_dir_img", "knee", "head", "src_bbox", "src_x")


def lock(score):
    """[v11.20] 정확히 읽은 마디의 음과 길이를 적어 둔다. 그림을 보고 짐작하는 뒤 단계(두 보표 빔·빔 끊기·자기 점검)가 이미 맞는 길이를 고쳐
    틀리게 만든 곡이 있었다(Ich will meine Seele tauchen: 8분음표 베이스를 32분음표로)"""
    ex = getattr(score, "_exact", None) or {}
    out = {}
    for r in ex.values():
        m = r["m"]
        es = [e for e in m.elements]
        if es and all(getattr(e, "exact_on", None) is not None or e.is_grace for e in es) and any(q is m for q in score.measures):
            out[id(m)] = (m, es, [{k: getattr(e, k, None) for k in _KEEP} for e in es], m.target_capacity, getattr(m, "staff_caps", None))
    score._locked = out


def restore(score):
    """적어 둔 대로 되돌린다 → 되돌린 마디 번호들"""
    done = set()
    for m, es, vals, cap, caps in (getattr(score, "_locked", None) or {}).values():
        if not any(q is m for q in score.measures):
            continue
        same = {id(e) for e in es}
        if {id(e) for e in m.elements} != same:
            gone = [e for e in m.elements if id(e) not in same]
            for a in list(score.arcs):
                if any(a.start is g or a.stop is g for g in gone):
                    score.arcs.remove(a)
            m.elements[:] = sorted(es, key=lambda e: e.src_x or 0)
            done.add(m.number)
        for e, v in zip(es, vals):
            for k, x in v.items():
                if getattr(e, k, None) != x:
                    setattr(e, k, x)
                    done.add(m.number)
        m.target_capacity, m.staff_caps = cap, caps
    return sorted(done)


def _put(score, m, r, bg, cg, full, ks):
    from score.model import Element
    grp, il, cap = r["grp"], r["il"], r["cap"]
    cs = r["chords"]
    vs = voices(cs)
    old_n = [e for e in m.elements if e.kind == "note" and e.src_bbox]
    old_r = [e for e in m.elements if e.kind == "rest" and e.src_bbox]
    cx = lambda e: e.src_bbox[0] + e.src_bbox[2] / 2.0
    cy = lambda e: e.src_bbox[1] + e.src_bbox[3] / 2.0
    used, new = set(), []
    gmap = {}

    def clef_at(sn, x):
        k = None
        for x_, k_, _g in r["clefs"].get(sn, []):
            if x_ < x or k is None:
                k = k_
        return k or "G"
    # 꾸밈음은 바로 뒤 음의 성부를 따른다
    for c in cs:
        if c.grace:
            nx = [o for o in cs if not o.grace and o.rest is None and o.sn == c.sn and o.x > c.x]
            c.voice = min(nx, key=lambda o: o.x).voice if nx else (c.sn, 1)
    short = {k for k, v in vs.items() if sum((c.dur for c in v), F(0)) < ((r["caps"] or {}).get(k[0]) or cap)}
    first = {}
    for c in sorted(cs, key=lambda c: c.x):
        if c.group is not None and c.group not in gmap:
            gmap[c.group] = bg
            bg += 1
        home, vn = c.voice
        items = [None] if c.rest is not None else c.heads
        gid = -1
        if len(items) > 1:
            gid, cg = cg, cg + 1
        for h in items:
            g = c.rest if h is None else h["g"]
            x, y = _mid(g)
            box = (int(round(g["x0"])), int(round(g["y0"])), int(round(g["x1"] - g["x0"])), int(round(g["y1"] - g["y0"])))
            pool = old_r if h is None else old_n
            near = [e for e in pool if id(e) not in used and abs(cx(e) - x) < (0.9 if h is None else 0.5) * il and abs(cy(e) - y) < (1.3 if h is None else 0.32) * il]
            e = min(near, key=lambda q: ((getattr(q, "stem_dir_img", None) or "") != ("up" if c.up else "down") if h else 0, abs(cx(q) - x) + abs(cy(q) - y))) if near else None
            if e is None:
                e = Element(kind="rest" if h is None else "note", duration_base=4, dotted=False, src_bbox=box, src_x=box[0], staff_no=c.sn)
                if h is not None and c.size and c.size < 0.95 and not c.grace:
                    e.cue = float(c.size)
            used.add(id(e))
            e.src_bbox, e.src_x = box, box[0]
            e.staff_no, e.voice_no, e.chord_group = c.sn, vn, gid
            e.home = (home, vn) if home != c.sn else None
            e.synthetic = e.auto_added = False
            b = c.base if id(c) not in full else F(4)
            e.breve = c.base == 8 and c.rest is None or bool(c.rest and c.rest["code"] in (0xE4E2, 0xE4F3))
            e.exact_rest = c.rest is not None and b == 4 and id(c) not in full
            e.trem2 = (c.trem[0], c.trem[1]) if c.trem and h is (c.heads or [None])[0] else None
            e.tup_gid = f"{m.number}:{c.tup[3]}" if c.tup else None
            e.duration_base, e.dotted, e.double_dot = _BASE[b], bool(c.dots), c.dots == 2
            e.in_triplet = bool(c.tup)
            e.tup_src, e.tup_hide = None, False
            if c.tup:
                e.tup_actual, e.tup_normal = c.tup[0], c.tup[1]
                e.tup_hide = c.tup[2] is None
                mates = sorted((q for q in cs if q.tup and q.tup[3] == c.tup[3]), key=lambda q: q.x)
                if c is mates[0] and c.tup[2] is not None:
                    e.tup_src = (float(c.tup[2][0] - sum(q.x for q in mates) / len(mates)), float(c.tup[2][1] - y))
            e.is_grace = bool(c.grace) and h is not None
            e.gap_voice = c.voice in short
            e.exact_on = None if c.grace else c.on
            e.clef_change = None
            if h is not None:
                e.beam_group = gmap[c.group] if c.group is not None else -1
                e.stem_dir_img = "up" if c.up else "down" if c.up is not None else getattr(e, "stem_dir_img", None)
                e.src_stem = tuple(float(v) for v in c.stem) if c.stem else None
                if not c.grace:
                    tip = (c.stem[1] if c.up else c.stem[2]) if c.stem else 0
                    e.src_beams = [tuple(float(v) for v in q) for q in sorted(c.beams, key=lambda q: (-(q[2] - q[0]) > -1.5 * il, abs((q[1] + q[3]) / 2.0 - tip)))] or None
                k = clef_at(c.sn, x)
                dia = _TOP[k] - int(round((y - grp[c.sn - 1][0]) / ((grp[c.sn - 1][4] - grp[c.sn - 1][0]) / 8.0)))
                e.exact_pitch = (_STEP[dia % 7], dia // 7)
                if (e.step, e.octave) != (_STEP[dia % 7], dia // 7):
                    e.step, e.octave = _STEP[dia % 7], dia // 7
                    e.alter = ks.get(e.step, 0)
                e.head = "x" if h["k"] == "xhead" else "diamond" if h["k"].startswith("dia") else ""
                e._orig = (e.step, e.octave, e.duration_base, e.src_x)
            else:
                e.beam_group = gmap[c.group] if c.group is not None else -1
            new.append(e)
            first.setdefault(c.sn, []).append((x, e))
    gs = {}
    for e in new:                                             # 두 보표에 걸친 빔
        e.knee, e.beam_cut = False, None
        if e.kind == "note" and not e.is_grace and e.beam_group is not None and e.beam_group >= 0:
            gs.setdefault(e.beam_group, []).append(e)
    for q in gs.values():
        if len({e.staff_no for e in q}) > 1 and len({e.stem_dir_img for e in q}) > 1:
            for e in q:
                e.knee = True
    a, b = m._src_bounds[0], m._src_bounds[1]
    keep = set(map(id, new))
    gone = [e for e in m.elements if id(e) not in keep]
    real = [e for e in new if e.kind == "note" and not e.is_grace] or [e for e in new]
    for g in gone:                                            # 버린 음에 달린 것은 가장 가까운 음으로
        if not g.src_bbox or not real:
            continue
        t = min(real, key=lambda e: (e.staff_no != g.staff_no, abs(cx(e) - cx(g)) + 0.3 * abs(cy(e) - cy(g))))
        if abs(cx(t) - cx(g)) < 1.6 * il:
            t.lyrics = t.lyrics or g.lyrics
            t.dynamic = t.dynamic or g.dynamic
            t.fermata = t.fermata or g.fermata
        for q in score.arcs:
            q.start, q.stop = (t if q.start is g else q.start), (t if q.stop is g else q.stop)
        for q in score.hairpins:
            q.start, q.stop = (t if q.start is g else q.start), (t if q.stop is g else q.stop)
    m.elements[:] = sorted(new, key=lambda e: (e.src_x or 0))
    nom = _nominal(score, m)
    m.target_capacity = None if cap == nom else float(cap)
    m.staff_caps = {k: float(v) for k, v in r["caps"].items()} if r["caps"] else None
    m.unexplained_heads = {}
    lo, hi = grp[0][0] - 6 * il, grp[-1][4] + 6 * il
    ok = lambda q: not (a - il < (q["box"][0] + q["box"][2]) / 2.0 < b + il and lo < (q["box"][1] + q["box"][3]) / 2.0 < hi and q.get("kind") == "head")
    score.ink_blobs = [q for q in getattr(score, "ink_blobs", None) or [] if ok(q)]
    score.suggestions = [q for q in getattr(score, "suggestions", None) or [] if q.get("measure") != m.number]
    return bg, cg


def _accidentals(score, only):
    """임시표마다 오른쪽의 같은 높이 머리를 찾는다. 사이에 다른 머리나 임시표가 끼어 멀어진 것도 잇는다(2도로 비켜 선 성부)"""
    ex = score._exact
    for n in only:
        r = ex[n]
        m, il, grp = r["m"], r["il"], r["grp"]
        a = m._src_bounds[0] - 3.5 * il
        acc = [g for g in score._glyphs if g.get("code") in _ACC and g["x0"] < m._src_bounds[1]]
        for sn, ys in enumerate(grp, 1):
            es = [e for e in m.elements if e.kind == "note" and e.staff_no == sn and e.src_bbox]
            if not es:
                continue
            lo, hi = min(e.src_bbox[1] for e in es) - il, max(e.src_bbox[1] + e.src_bbox[3] for e in es) + il
            gs = [g for g in acc if lo < _mid(g)[1] < hi and g["x0"] > (r["head_end"][sn] - 0.1 * il if sn in r.get("head_end", {}) else a)]
            box = [(e.src_bbox[0], e.src_bbox[0] + e.src_bbox[2]) for e in es] + [(g["x0"], g["x1"]) for g in gs]
            got = {}
            for g in sorted(gs, key=lambda g: -g["x0"]):
                y = _mid(g)[1] if g["code"] not in (0xE260, 0xE264) else g["y1"] - 0.55 * il * (g["y1"] - g["y0"]) / (2.6 * il)
                c = []
                for e in es:
                    gap = e.src_bbox[0] - g["x1"]
                    if id(e) in got or abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - y) > 0.33 * il or not -0.3 * il <= gap <= 5.0 * il:
                        continue
                    # 사이가 비어 있으면(1.1칸 넘게) 그 음의 임시표가 아니다
                    x, free = g["x1"], 0.0
                    for p, q in sorted(b for b in box if b[1] > g["x1"] and b[0] < e.src_bbox[0]):
                        free = max(free, p - x)
                        x = max(x, q)
                    free = max(free, e.src_bbox[0] - x)
                    if free < 1.15 * il:
                        c.append((gap, id(e), e))
                if c:
                    e = min(c, key=lambda t: t[:2])[2]
                    got[id(e)] = g
            for e in es:
                g = got.get(id(e))
                kind = _ACC[g["code"]][0] if g else None
                e.exact_acc = kind
                if e.accidental != kind:
                    e.accidental = kind
                    e.acc_dx = None
                if g:
                    e.acc_dx = _mid(g)[0] - (e.src_bbox[0] + e.src_bbox[2] / 2.0)


def repitch(score):
    """뒤의 손질이 음자리표를 다르게 보고 옮긴 음을 읽은 높이로 되돌린다. 사람이 고치기 전, 악보를 짓는 동안에만 부른다"""
    n = 0
    for m in score.measures:
        for e in m.elements:
            p = getattr(e, "exact_pitch", None)
            if p and hasattr(e, "exact_acc") and e.accidental != e.exact_acc:
                e.accidental = e.exact_acc
            if e.kind == "note" and p and (e.step, e.octave) != p:
                e.step, e.octave = p
                e._orig = (e.step, e.octave, e.duration_base, e.src_x)
                n += 1
    _alters(score, {m.number for m in score.measures if any(getattr(e, "exact_pitch", None) for e in m.elements)})
    return n


def _alters(score, only):
    """임시표는 같은 보표·같은 높이의 뒤 음에 마디 끝까지 미치고, 붙임줄로 이어진 음에도 미친다"""
    from score.model import _alter_map
    ACC = {"sharp": 1, "flat": -1, "natural": 0, "double-sharp": 2, "flat-flat": -2, "dsharp": 2, "dflat": -2}
    tied = {id(a.stop): a.start for a in score.arcs if a.kind == "tie" or (getattr(a.start, "is_grace", False) and (a.start.step, a.start.octave) == (a.stop.step, a.stop.octave))}
    for m in sorted(score.measures, key=lambda m: m.number):
        if m.number not in only:
            continue
        ks, now = _alter_map(score.key_at(m.number)), {}
        for e in sorted((e for e in m.elements if e.kind == "note"), key=lambda e: (e.src_bbox[0] + e.src_bbox[2] / 2.0, not e.accidental)):
            k = (e.staff_no, e.step, e.octave)
            if e.accidental in ACC:
                e.alter = now[k] = ACC[e.accidental]
            elif k in now:
                e.alter = now[k]
            else:
                t = tied.get(id(e))
                e.alter = t.alter if t is not None and (t.step, t.octave) == (e.step, e.octave) else ks.get(e.step, 0)
