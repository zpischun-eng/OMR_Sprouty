"""[v10.30] 그림으로만 찍힌 코드 이름을 글자 모양으로 읽는다.

글자 인식(Tesseract)은 낱말 사전에 없는 'A♭7'·'D♭/E♭'를 'Ab7'(18%)·'Db/E>'로 읽거나 ♭을 놓친다. 코드 이름은 쓰이는 글자가 스무 남짓뿐이고
문법이 정해져 있어, 조각마다 앱에 든 글꼴과 견주고 코드 문법에 맞는 것 가운데 가장 닮은 것을 고르면 된다.
"""
import itertools

import cv2
import numpy as np

_CH = "ABCDEFGmMajsud79642513#/+()"
_T = {}


def _refs():
    if not _T:
        from .pdf_glyphs import _norm, _ref_shapes
        from .rebuild import _glyph
        for c in _CH + "bi":
            _T[c] = list(_ref_shapes(c))
        for c, cp in (("b", 0xE260), ("#", 0xE262)):
            g = _glyph(chr(cp), 40.0)
            if g is not None and g.any():
                y, x = np.nonzero(g)
                g = g[y.min():y.max() + 1, x.min():x.max() + 1]
                _T[c] = _T[c] + [(_norm(g * 255.0), g.shape[1] / g.shape[0])]
    return _T


def _rank(a, rel, root):
    """조각 하나와 닮은 글자들 [(점수, 글자)…]. rel: 근음 글자 키에 견준 높이."""
    from .pdf_glyphs import _norm
    n, asp, out = _norm(a.astype(np.uint8) * 255).ravel(), a.shape[1] / float(a.shape[0]), []
    for c, L in _refs().items():
        if root != (c in "ABCDEFG") and root:
            continue
        if c in "mMajsud" and c != "j" and c != "d" and c not in "M" and rel > 0.95:       # 소문자는 근음보다 낮다
            continue
        if c in "ABCDEFGM" and rel < 0.8 or c == "b" and rel < 0.6:
            continue
        v = [float(np.corrcoef(n, t.ravel())[0, 1]) - 0.5 * max(0.0, abs(np.log(asp / q)) - 0.22) for t, q in L]
        if v:
            out.append((max(v), c))
    out.sort(reverse=True)
    if len(out) > 1 and {out[0][1], out[1][1]} == {"C", "G"} and out[0][0] >= 0.7:      # 둘은 오른쪽 가운데의 가로획으로 갈린다
        h, w = a.shape
        bar = float(a[int(0.42 * h):int(0.66 * h), int(0.6 * w):].mean())
        if bar < 0.04 or bar > 0.18:
            c = "C" if bar < 0.04 else "G"
            out = [(min(0.95, out[0][0] + 0.1), c)] + [(0.5 if k in "CG" else v, k) for v, k in out if k != c]
    return out


def _parts(gray, box, il, grow=1.0):
    """box에서 시작해 오른쪽으로 0.55칸 안에 이어지는 조각들(페이지 좌표). 오선·음표에 이어진 큰 조각은 없는 것으로."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = int(max(0, x0 - 2)), int(max(0, y0 - 0.9 * il)), int(min(W, x1 + grow * il)), int(min(H, y1 + 0.45 * il))
    if X1 - X0 < 4 or Y1 - Y0 < 4:
        return []
    n, lab, st, _c = cv2.connectedComponentsWithStats((gray[Y0:Y1, X0:X1] < 140).astype(np.uint8), connectivity=8)
    q = []
    for j in range(1, n):
        x, y, w, h, a = (int(v) for v in st[j])
        if a < 0.02 * il * il or y == 0 or y + h == Y1 - Y0 or h > 3.0 * il or w > 2.4 * il:
            continue
        if min(Y0 + y + h, y1) - max(Y0 + y, y0) < 0.35 * h:
            continue
        q.append((X0 + x, Y0 + y, X0 + x + w, Y0 + y + h, lab[y:y + h, x:x + w] == j))
    q.sort(key=lambda t: t[0])
    out = []
    for t in q:
        if not out:
            if t[0] > x0 + 0.4 * il:
                return []
            out.append(t)
        elif t[0] - max(p[2] for p in out) <= 0.55 * il:
            out.append(t)
        else:
            break
    if out and out[-1][2] >= X1 - 1 and X1 < W:
        out.pop()
    return out


def read(gray, box, il, grow=1.0):
    """코드 이름 → (글자, 점수, (x0, y0, x1, y1)) 또는 None."""
    from score import chords as _ch
    ps = _parts(gray, box, il, grow)
    if not ps:
        return None
    # 'i'의 점처럼 위아래로 겹친 조각은 합친다
    q = []
    for p in ps:
        if q and p[0] < q[-1][2] - 0.6 * (p[2] - p[0]) and (p[3] <= q[-1][1] or p[1] >= q[-1][3]):
            a = q.pop()
            b = (min(a[0], p[0]), min(a[1], p[1]), max(a[2], p[2]), max(a[3], p[3]))
            m = np.zeros((b[3] - b[1], b[2] - b[0]), bool)
            for s in (a, p):
                m[s[1] - b[1]:s[3] - b[1], s[0] - b[0]:s[2] - b[0]] |= s[4]
            q.append(b + (m,))
        else:
            q.append(p)
    rh = float(q[0][3] - q[0][1])
    if not 0.75 * il <= rh <= 2.3 * il:
        return None
    best = None
    ranks = []
    for k, p in enumerate(q[:9]):
        r = [t for t in _rank(p[4], (p[3] - p[1]) / rh, k == 0) if t[0] >= 0.6][:4]
        if k == 0 and (not r or r[0][0] < 0.72):
            return None
        if not r:
            break
        ranks.append(r)
    for n in range(len(ranks), 0, -1):
        for cs in itertools.product(*[r[:3] if n > 4 else r for r in ranks[:n]]):
            t = "".join(c for _v, c in cs)
            if not _ch.is_chord_text(t):
                continue
            v = [s for s, _c in cs]
            sc = 0.5 * (sum(v) / n) + 0.5 * min(v)
            if min(v) >= 0.66 and (best is None or sc > best[1]):
                best = (t, sc, n)
        if best:
            break
    if best is None:
        return None
    t, sc, n = best
    if n < len(q) and n < 9 and q[n][0] - q[n - 1][2] < 0.3 * il:              # 바로 붙은 나머지를 못 읽었다 — 일부만 읽은 이름은 틀린 이름이다
        return None
    if ranks[0][0][1] != t[0] and ranks[0][0][0] - dict((c, s) for s, c in ranks[0])[t[0]] > 0.02:
        return None
    if len(ranks[0]) > 1 and ranks[0][0][0] - ranks[0][1][0] < 0.03:
        return None
    b = q[:n]
    return t, sc, (min(p[0] for p in b), min(p[1] for p in b), max(p[2] for p in b), max(p[3] for p in b))


def complete(gray, score, staff_groups, items):
    """첫 보표 위의 코드 줄에서 근음 글자를 모두 찾아, 글자로 읽힌 것(items)에 없거나 일부만 읽힌 코드 이름을 채운다.
    한 이름이 글자와 그림 조각으로 나뉘어 든 PDF('G'는 글자, ♭은 그림 — 겁쟁이), 글자 인식이 놓친 한 글자 코드(가시). 반환: (새 items, 넣거나 고친 이름들)."""
    from score import chords as _ch
    from .chord_ocr import _mask_known
    H, W = gray.shape[:2]
    lines = sorted(staff_groups or {})
    found = []
    for li, ln in enumerate(lines):
        grp = staff_groups[ln]
        if not grp:
            continue
        top = grp[0][0]
        il = (grp[0][4] - top) / 4.0
        if il < 8:
            continue
        pb = staff_groups[lines[li - 1]][-1][4] if li and staff_groups[lines[li - 1]] else 0
        y0, y1 = int(max(0, pb + 0.4 * il, top - 10.2 * il)), int(max(0, top - 0.3 * il))
        if y1 - y0 < 1.5 * il:
            continue
        band = _mask_known(gray[y0:y1].copy(), score, y0, y1, il)
        n, lab, st, _c = cv2.connectedComponentsWithStats((band < 140).astype(np.uint8), connectivity=8)
        end = -1.0
        for j in sorted(range(1, n), key=lambda j: st[j][0]):
            x, y, w, h, a = (int(v) for v in st[j])
            if not (0.95 * il <= h <= 2.2 * il and 0.5 * il <= w <= 2.0 * il) or y == 0 or y + h == y1 - y0 or a < 0.1 * w * h:
                continue
            r0 = _rank(lab[y:y + h, x:x + w] == j, 1.0, True)
            if not r0 or r0[0][0] < 0.78:
                continue
            r = read(gray, (x, y0 + y, x + w, y0 + y + h), il, 9.0)
            if not r or r[1] < 0.8 or r[0][0] != r0[0][1]:
                continue
            q = r[2]
            pre = gray[int(q[1]):int(q[1] + h), int(max(0, q[0] - 0.42 * il)):int(max(1, q[0] - 1))]       # 왼쪽에 바로 붙은 글자가 있으면 낱말의 일부다('/E'·'BA')
            if pre.size and (pre < 140).sum() > 0.02 * il * il:
                continue
            found.append((ln, il, top, r))
    if not found:
        return items, []

    def off(ln, y):
        return staff_groups[ln][0][0] - y
    chd = [it for it in items if (it.get("text") or "")[:1].isupper() and _ch.is_chord_text((it.get("text") or "").strip())]
    o = sorted(off(ln, (r[2][1] + r[2][3]) / 2.0) for ln, _i, _t, r in found)
    if len(found) < 3 or len({r[0] for *_q, r in found}) < 2:
        return items, []
    md, il = o[len(o) // 2], found[0][1]
    if sum(abs(v - md) <= 2.4 * il for v in o) < 0.6 * len(o):
        return items, []
    out, new = list(items), []
    for ln, il, top, r in found:
        x0, y0, x1, y1 = r[2]
        if abs(off(ln, (y0 + y1) / 2.0) - md) > (2.4 if len(r[0]) > 1 else 1.8) * il:
            continue

        def over(it):
            iw = max(1.0, it["x1"] - it["x0"])
            return min(x1, it["x1"]) - max(x0, it["x0"]) > 0.45 * iw and abs(it["y"] - (y0 + y1) / 2.0) < 1.0 * il
        inside = [it for it in out if it.get("x0") is not None and it.get("x1") is not None and it.get("y") is not None and it.get("kind", "text") == "text" and over(it)]
        wide = [it for it in out if it not in inside and it.get("x0") is not None and it.get("x1") is not None and it.get("y") is not None
                and min(x1, it["x1"]) - max(x0, it["x0"]) > 0.45 * (x1 - x0) and abs(it["y"] - (y0 + y1) / 2.0) < 1.0 * il]
        if wide:                                                                     # 더 긴 글자의 일부(이미 읽힌 이름·지시어)
            continue
        same = [it for it in inside if it in chd]
        if same:
            t0 = (same[0].get("text") or "").replace(" ", "").replace("♭", "b").replace("♯", "#")
            if len(same) == 1 and (len(t0) > len(r[0]) or _ch.parse(t0) == _ch.parse(r[0]) or t0[0] != r[0][0]):
                continue
        for it in inside:
            out = [q for q in out if q is not it]
        out.append({"text": r[0], "kind": "text", "x0": float(x0), "x1": float(x1), "y": (y0 + y1) / 2.0, "h": float(y1 - y0), "src": "ocr", "sure": True})
        new.append(r[0])
    return out, new
