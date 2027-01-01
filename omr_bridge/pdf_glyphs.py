# omr_bridge/pdf_glyphs.py
"""[v10.10] PDF 속 음악 글꼴 읽기 — 악보 프로그램이 만든 PDF에는 음표 머리·임시표·쉼표·꼬리·음자리표가 '글자'로 들어 있다.
그림에서 짐작할 필요 없이 무엇이 어디에 있는지 그대로 안다.

글자 번호는 글꼴마다(파일마다 다시 매기기도 한다) 다르므로 번호표를 쓰지 않고 모양을 본다: 글자를 하나씩 따로 그려
우리 음악 글꼴(SMuFL)의 기호와 견준다. 따로 그린 모양이 쪽 그림의 그 자리 잉크와 같은지도 확인한다.
머리나 음자리표가 하나라도 있는 글꼴만 음악 글꼴로 친다(코드 이름·가사의 글자와 섞이지 않게)."""
import ctypes
import re
import threading

import cv2
import numpy as np

# 내부 키 → (SMuFL 코드, 가로 오차, 세로 오차)
_TPL = {
    "head": 0xE0A4, "half": 0xE0A3, "whole": 0xE0A2, "xhead": 0xE0A9,
    "sharp": 0xE262, "flat": 0xE260, "natural": 0xE261, "dsharp": 0xE263, "dflat": 0xE264,
    "rest1": 0xE4E3, "rest4": 0xE4E5, "rest8": 0xE4E6, "rest16": 0xE4E7, "rest32": 0xE4E8,
    "flag8u": 0xE240, "flag8d": 0xE241, "flag16u": 0xE242, "flag16d": 0xE243, "flag32u": 0xE244, "flag32d": 0xE245,
    "dot": 0xE1E7, "clefG": 0xE050, "clefF": 0xE062, "clefC": 0xE05C, "clefG8": 0xE052,
    "common": 0xE08A, "cut": 0xE08B, "segno": 0xE047, "coda": 0xE048, "fermata": 0xE4C0, "fermatab": 0xE4C1,
    "wiggle": 0xEAA9, "breath": 0xE4CE, "accent": 0xE4A0, "tenuto": 0xE4A4, "marcato": 0xE4AC,
    "trill": 0xE566, "mordent": 0xE56C, "imordent": 0xE56D, "turn": 0xE567,
    **{f"ts{d}": 0xE080 + d for d in range(10)}, **{f"tup{d}": 0xE880 + d for d in range(2, 10)},
}
# [v11.0] 표준 번호(SMuFL)로만 아는 기호: 모양이 비슷해 그림으로는 가리기 어렵거나 견줄 틀이 없던 것
_CODE = {cp: k for k, cp in _TPL.items()}
_CODE.update({0xE4A1: "accent", 0xE4A2: "staccato", 0xE4A3: "staccato", 0xE4A5: "tenuto", 0xE4A6: "staccatissimo", 0xE4A7: "staccatissimo",
              0xE4A8: "staccatissimo", 0xE4A9: "staccatissimo", 0xE4AD: "marcato", 0xE4E4: "rest1", 0xE4F4: "rest1", 0xE4F5: "rest1", 0xEAAA: "wiggle",
              0xE4CF: "breath", 0xE4D0: "breath", 0xE053: "clefG8a"})          # [v11.30] 위에 8이 붙은 높은음자리표
_CORE = ("head", "half", "whole", "clefG", "clefF", "rest4", "rest8", "xhead")
_ART_KEYS = ("accent", "tenuto", "staccato", "staccatissimo", "marcato")
_LOCK = threading.Lock()
_CACHE = {}
UNKNOWN = []                          # 마지막 쪽에서 알아보지 못한 글자(점검용)


def _norm(a):
    return cv2.GaussianBlur(cv2.resize(a.astype(np.float32), (36, 48), interpolation=cv2.INTER_AREA), (0, 0), 1.6)


_TPL_IMG = {}


def _templates():
    """{키: (정규화 그림, 너비 칸, 높이 칸, 속 채움 비율)}"""
    if not _TPL_IMG:
        from .rebuild import _glyph
        for k, cp in _TPL.items():
            g = _glyph(chr(cp), 40.0)
            if g is None or not g.any():
                continue
            y, x = np.nonzero(g)
            g = g[y.min():y.max() + 1, x.min():x.max() + 1]
            _TPL_IMG[k] = (_norm(g * 255.0), g.shape[1] / 40.0, g.shape[0] / 40.0, float(g.mean()))
            if k == "segno":                                 # 거꾸로 기운 세뇨를 쓰는 글꼴도 있다
                _TPL_IMG["segno~"] = (_norm(g[:, ::-1] * 255.0),) + _TPL_IMG[k][1:]
    return _TPL_IMG


def classify(a, il):
    """[v10.20] 꼬리는 획 수가 곧 종류다 — 모양 점수로는 획이 둘인 것과 셋인 것이 섞였다(정말 사랑했을까·당신과의 키스를)."""
    r = _classify(a, il)
    if r and r[0].startswith("flag"):
        b = a > 127
        n = sorted(_bars(b[:, int(f * b.shape[1])]) for f in (0.2, 0.3, 0.4, 0.5, 0.6))[2]
        if n in (1, 2, 3):
            return f"flag{4 * 2 ** n}{r[0][-1]}", r[1], r[2]
    return r


def _classify(a, il):
    """따로 그린 글자(어두움이 큰 값 0~255) → (키, 점수, 크기 비) 또는 None."""
    h, w = a.shape[0] / il, a.shape[1] / il
    n = _norm(a)
    best = []
    for k, (t, tw, th, _f) in _templates().items():
        if min(tw, w) < 0.25 or min(th, h) < 0.25:          # 가느다란 것은 모양으로 가릴 수 없다
            continue
        rw, rh = w / tw, h / th
        s = (rw * rh) ** 0.5
        if not (0.42 <= s <= 1.35) or not (0.68 <= rw / rh <= 1.47):
            continue
        c = float(np.corrcoef(n.ravel(), t.ravel())[0, 1])
        # 숫자(박자표)와 잇단 숫자는 모양이 비슷해 크기로 가린다
        if k.startswith("ts") and not 0.8 <= s <= 1.25:
            continue
        best.append((c - 0.08 * abs(np.log(s)), c, k, s))
    best.sort(reverse=True)
    if best:
        k = best[0][2].rstrip("~")
        rival = next((q[1] for q in best[1:] if q[2].rstrip("~") != k and q[2][:4] != k[:4]), 0.0)
        if best[0][1] >= (0.62 if k.startswith("flag") else 0.74) and best[0][1] - rival >= 0.08:
            return k, best[0][1], best[0][3]
    big = sorted(((c, k, s) for _p, c, k, s in best if k.startswith("ts") and 0.85 <= s <= 1.15), reverse=True)      # 박자표 숫자는 글꼴마다 멋이 달라 숫자끼리만 겨룬다
    if big and big[0][0] >= 0.62 and big[0][0] - (big[1][0] if len(big) > 1 else 0.0) >= 0.08 and all(
            c < big[0][0] + 0.06 or k[-1] == big[0][1][-1] for _p, c, k, s in best):
        return big[0][1], big[0][0], big[0][2]
    same = [(c, k, s) for _p, c, k, s in best if 0.9 <= s <= 1.1]                 # 크기까지 같은 것끼리(기울기가 다른 쉼표)
    same.sort(reverse=True)
    if same and same[0][1].startswith("rest") and same[0][0] >= 0.62 and same[0][0] - (same[1][0] if len(same) > 1 else 0.0) >= 0.06:
        return same[0][1], same[0][0], same[0][2]
    tup = sorted(((c, k, s) for _p, c, k, s in best if k.startswith("tup") and 0.62 <= s <= 0.95), reverse=True)      # 기운 잇단 숫자
    if tup and tup[0][0] >= 0.63 and tup[0][0] - (tup[1][0] if len(tup) > 1 else 0.0) >= 0.08 and all(c < tup[0][0] or k == tup[0][1] for _p, c, k, s in best):
        return tup[0][1], tup[0][0], tup[0][2]
    if 0.3 <= h <= 0.62 and 0.9 <= w <= 1.9 and w / h >= 2.4:                      # 겹점이 한 글자로 든 것
        n_, _l, st, _c = cv2.connectedComponentsWithStats((a > 127).astype(np.uint8), connectivity=8)
        if n_ == 3 and all(0.75 <= q[2] / q[3] <= 1.33 and q[4] > 0.55 * q[2] * q[3] for q in st[1:]):
            return "ddot", 1.0, h / 0.4
    if 0.28 <= h <= 0.62 and 0.8 <= w / h <= 1.25 and (a > 127).mean() > 0.52:     # 해상도가 낮은 점(네 귀가 비고 가운데가 참)
        q = max(1, a.shape[0] // 6)
        if a[a.shape[0] // 4:-(a.shape[0] // 4), a.shape[1] // 4:-(a.shape[1] // 4)].min() > 127 and max(a[:q, :q].max(), a[-q:, -q:].max(), a[:q, -q:].max(), a[-q:, :q].max()) < 128:
            return "dot", 1.0, h / 0.4
    if 0.2 <= h <= 0.75 and 0.2 <= w <= 0.75 and 0.8 <= w / h <= 1.25 and (a > 127).mean() > 0.68:
        return "dot", 1.0, h / 0.4
    # 아르페지오 물결 한 토막: 가늘고 긴, 가운데가 좌우로 한 번 이상 오가는 획
    if 2.0 <= h <= 3.6 and 0.35 <= w <= 0.95 and h / w >= 2.8:
        b = a > 127
        r = b.sum(1) > 0
        mid = (b * np.arange(b.shape[1])).sum(1)[r] / b.sum(1)[r]
        d = np.sign(mid - mid.mean())
        if np.ptp(mid) > 0.25 * il * w and (np.diff(d[d != 0]) != 0).sum() >= 2 and b.sum(1).max() <= 0.95 * b.shape[1]:
            return "wiggle", 1.0, 1.0
    # 세뇨: 글꼴마다 S의 기울기가 다르지만, 큰 획 하나와 그 양옆 가운데 높이에 떨어진 둥근 점 둘인 것은 같다
    if 1.9 <= h <= 4.0 and 1.3 <= w <= 3.2:
        k, _l, st, _c = cv2.connectedComponentsWithStats((a > 127).astype(np.uint8), connectivity=8)
        q = sorted((tuple(int(v) for v in s) for s in st[1:] if s[4] > 0.01 * il * il), key=lambda s: s[4])
        if len(q) == 3 and q[2][3] >= 0.9 * a.shape[0] and all(0.2 * il < v < 0.75 * il for s in q[:2] for v in s[2:4]) \
                and all(s[4] > 0.65 * s[2] * s[3] for s in q[:2]) and abs(q[0][1] - q[1][1]) < 0.35 * a.shape[0] \
                and min(q[0][0], q[1][0]) < 0.2 * a.shape[1] and max(q[0][0] + q[0][2], q[1][0] + q[1][2]) > 0.8 * a.shape[1]:
            return "segno", 1.0, h / 3.0
    if 1.9 <= h <= 4.6 and 1.0 <= w <= 4.2:
        from .chord_ocr import _is_coda
        if _is_coda(a > 127, il):
            return "coda", 1.0, h / 3.4
    # 기타 코드 그림: 세로줄 넷 이상과 가로줄 넷 이상이 만든 격자
    if 2.2 <= h <= 7.0 and 2.0 <= w <= 6.5:
        b = a > 100
        if _bars(b.mean(0) > 0.6) >= 4 and _bars(b.mean(1) > 0.6) >= 4:
            return "fret", 1.0, 1.0
    # 온쉼표·2분쉼표: 꽉 찬 네모
    if 0.9 <= w <= 2.2 and 0.35 <= h <= 0.8 and (a > 127).mean() > 0.93:
        return "rest1", 1.0, w / 1.13
    return None


def _bars(v):
    """참인 토막의 수."""
    v = np.concatenate([[0], v.astype(int), [0]])
    return int((np.diff(v) == 1).sum())


def _family(name):
    name = re.sub(r"^[A-Z]{6}\+", "", name or "")
    return re.sub(r"o\d+I?S\d+$", "", name)


def read_page(pdf_path, page_index, dpi, x0, y0, il, gray=None):
    """[{key, x0, y0, x1, y1, ox, oy, size}] — 인식 좌표(그림 화소). 음악 글꼴이 없으면 빈 목록.
    ox, oy는 글자 기준점. gray(쪽 그림)를 주면 그 자리에 정말 그 잉크가 있는지 확인한다."""
    with _LOCK:
        return _read_page(pdf_path, page_index, dpi, x0, y0, il, gray)


def _dropped(pg, R, S, H, cx, cy, seen, sample):
    """[v11.0] pdfium은 똑같은 글자가 바로 곁에 또 있으면 '두껍게 보이려고 겹쳐 찍은 글자'로 여겨 글자 목록에서 뺀다. 그래서 3도 화음의 아래 머리가
    사라졌다(Demain fera un an 12마디). 목록에 없는 글자 덩어리를 쪽에서 직접 찾아, 글꼴·크기가 같은 이웃의 글자로 되살린다."""
    def info(o):
        f = R.FPDFTextObj_GetFont(o)
        l, b, r, t = (ctypes.c_float() for _ in range(4))
        if not f or not R.FPDFPageObj_GetBounds(o, ctypes.byref(l), ctypes.byref(b), ctypes.byref(r), ctypes.byref(t)):
            return None
        return ctypes.addressof(f.contents), l.value, b.value, r.value - l.value, t.value - b.value
    lost, near = [], {}
    for o in pg.get_objects(max_depth=1):
        if o.type != R.FPDF_PAGEOBJ_TEXT:
            continue
        a = ctypes.addressof(o.raw.contents)
        if a in seen and a not in sample:
            continue
        q = info(o.raw)
        if q is None:
            continue
        if a in sample:
            near.setdefault((q[0], round(q[3], 1), round(q[4], 1)), []).append((q, sample[a]))
        else:
            lost.append(q)
    out = []
    while lost:                                               # [v11.30] 되살린 글자를 다시 이웃으로 삼는다 — 긴 물결선은 남은 토막에서 멀리까지 이어진다
        found, left = [], []
        for q in lost:
            c = [(abs(p[1] - q[1]) + abs(p[2] - q[2]), p, s) for dw in (0, -0.1, 0.1) for dh in (0, -0.1, 0.1)
                 for p, s in near.get((q[0], round(round(q[3], 1) + dw, 1), round(round(q[4], 1) + dh, 1)), ())]
            d, p, s = min(c, key=lambda t: t[0]) if c else (None, None, None)
            if c and 0.05 < d < 3.0 * max(q[3], q[4]):        # 바로 곁에 있어서 빠진 것만(제자리에 겹쳐 찍은 것은 정말 같은 글자다)
                got = [(k, x + (q[1] - p[1]) * S, y - (q[2] - p[2]) * S) for k, x, y in s]
                out += got
                found.append((q, got))
            else:
                left.append(q)
        if not found:
            break
        for q, got in found:
            near.setdefault((q[0], round(q[3], 1), round(q[4], 1)), []).append((q, got))
        lost = left
    return out


def _read_page(pdf_path, page_index, dpi, cx, cy, il, gray):
    import pypdfium2 as pdfium
    import pypdfium2.raw as R
    S = dpi / 72.0
    doc = pdfium.PdfDocument(pdf_path)
    pg = doc[page_index]
    tp = pg.get_textpage()
    H = pg.get_size()[1]
    occ, uniq, first = [], {}, {}
    buf, fl = ctypes.create_string_buffer(256), ctypes.c_int()
    x_, y_, m_ = ctypes.c_double(), ctypes.c_double(), R.FS_MATRIX()
    seen, sample = set(), {}
    for j in range(tp.count_chars()):
        u = R.FPDFText_GetUnicode(tp, j)
        q_ = R.FPDFText_GetTextObject(tp, j)
        if q_:
            seen.add(ctypes.addressof(q_.contents))
        # [v10.30] 글자 번호를 1번부터 다시 매긴 글꼴(너에게 난·고해·클래식)은 음표 머리가 6번, 꼬리가 9번이다 — pdfium이 끼워 넣은 빈칸·줄바꿈만 거른다
        if u == 0 or u == 32 or (u < 32 and R.FPDFText_IsGenerated(tp, j) == 1) or 0xAC00 <= u <= 0xD7A3 or 0x4E00 <= u <= 0x9FFF:
            continue
        o = R.FPDFText_GetTextObject(tp, j)
        f = R.FPDFTextObj_GetFont(o) if o else None
        if not f or not R.FPDFText_GetMatrix(tp, j, ctypes.byref(m_)):
            continue
        fs = R.FPDFText_GetFontSize(tp, j)
        k = (ctypes.addressof(f.contents), u, round(m_.a * fs, 2), round(m_.b * fs, 2), round(m_.c * fs, 2), round(m_.d * fs, 2))
        R.FPDFText_GetCharOrigin(tp, j, ctypes.byref(x_), ctypes.byref(y_))
        if k not in uniq:
            R.FPDFText_GetFontInfo(tp, j, buf, 256, ctypes.byref(fl))
            uniq[k] = (f, u, (m_.a, m_.b, m_.c, m_.d), fs, buf.value.decode("latin1", "replace"))
            first[k] = (x_.value * S - cx, (H - y_.value) * S - cy)
        occ.append((k, x_.value * S - cx, (H - y_.value) * S - cy))
        sample.setdefault(ctypes.addressof(o.contents), []).append(occ[-1])
    occ += _dropped(pg, R, S, H, cx, cy, seen, sample)
    pieces = _image_pieces(pg, S, H, cx, cy, il)
    if not (occ or pieces) or len(uniq) > 1500:
        return []
    shape, UNKNOWN[:] = {}, []
    coded = {}
    known = {}
    for h_, a, x, y in pieces:                              # [v10.20] 기호 하나하나가 작은 그림으로 든 PDF(한남자)
        k = ("img", h_, a.shape)
        if k not in known:
            c = classify(a, il)
            known[k] = c
            if c:
                shape[k] = (c, (a, 0.0, 0.0), "img")
            else:
                UNKNOWN.append(("img", 0, a, sum(1 for q in pieces if q[0] == h_)))
        if known[k]:
            occ.append((k, x, y))
    for k, (f, u, mt, fs, name) in uniq.items():
        a = None
        for how in ((1, 0) if u < 32 else (0, 1)):          # 유니코드로 안 되는 글꼴은 글자 번호로
            b = _draw_one(R, doc, f, u, mt, fs, S, il, how)
            if b is None:
                continue
            v = None if gray is None else _on_page(gray, b[0], first[k][0] + b[1], first[k][1] + b[2])
            if gray is None or v is None or v >= 0.8:
                a = b
                break
        if a is None:
            continue
        c = classify(a[0], il)
        if 0xE000 <= u <= 0xF3FF:                            # [v11.0] 표준 번호와 모양이 같은지 글꼴마다 세어 둔다
            coded.setdefault(name, []).append((k, u, a, c))
        if c and c[0] == "fret" and u < 32:                 # 제목의 한글 한 글자('를')가 격자로 보인다
            c = None
        if not c and 0.8 <= a[0].shape[0] / il <= 1.8 and 0.35 <= a[0].shape[1] / il <= 1.3:      # [v10.50] 보통 기울임 글꼴로 찍은 잇단 숫자(정말 사랑했을까의 6)
            v = sorted(((looks_like(a[0], q) or 0.0, q) for q in "3456789"), reverse=True)
            if v[0][1] in "5679" and v[0][0] >= 0.58 and v[0][0] - v[1][0] >= 0.08:
                c = ("text" + v[0][1], float(v[0][0]), 0.8)     # 잇단음인지는 tuplets_from_digits가 길이로 가린다
        if not c:
            UNKNOWN.append((name, u, a[0], sum(1 for q in occ if q[0] == k)))
        else:
            shape[k] = (c, a, _family(name))
    sm = set()
    for name, q in coded.items():
        same = sum(1 for _k, u, _a2, c in q if c and _CODE.get(u, "")[:4] == c[0][:4])
        diff = sum(1 for _k, u, _a2, c in q if c and c[1] >= 0.86 and u in _CODE and _CODE[u] not in ("staccato", "rest1") and _CODE[u][:4] != c[0][:4])
        if same >= 3 and diff <= 0.25 * same:
            sm.add(name)
    if sm:                                                   # 번호를 믿을 수 있는 글꼴이 있으면, 같은 PDF의 글자 수가 적은 짝 글꼴(MScoreText 등)도 번호를 따른다
        sm |= {n_ for n_, q in coded.items() if not any(c and c[1] >= 0.86 and u in _CODE and _CODE[u] not in ("staccato", "rest1") and _CODE[u][:4] != c[0][:4]
                                                        for _k, u, _a2, c in q)}
    code_of = {}
    for name in sm:
        for k, u, a, _c in coded[name]:
            key = _CODE.get(u, f"sym:{u:X}")
            t = _templates().get(key)
            size = (a[0].shape[0] / il / t[2]) if t else 1.0
            shape[k] = ((key, 1.0, size), a, "smufl")
            code_of[k] = u
    ck = {}
    for (c, _a, fam) in shape.values():
        if c[0] in _CORE and c[1] >= 0.86:
            ck.setdefault(fam, set()).add(c[0])
    # 머리·음자리표·쉼표가 두 가지는 있어야 음악 글꼴이다('o'가 온음표로 보이는 보통 글꼴을 거른다)
    core = {fam for fam, v in ck.items() if len(v) >= 2 and "head" in v or len(v) >= 3}
    if sm:
        core.add("smufl")
    ok = {}
    out = []
    for k, x, y in occ:
        if k not in shape or (shape[k][2] not in core and shape[k][0][0] not in ("fret", "tup3", "text5", "text6", "text7", "text9")):
            continue
        (key, sc, size), (img, dx, dy), _fam = shape[k]
        if key == "tup3" and _fam not in core:
            key = "text3"                                     # [v10.30] 보통 기울임 글꼴로 찍은 3 — 셋잇단인지는 rebuild._mark_triplets가 가린다(넌 감동이었어 43마디)
        X, Y = x + dx, y + dy
        h, w = img.shape
        if gray is not None and k[0] == "img":
            ok[k] = (1.0, 9)                                  # 그림 조각은 늘 제 모양 그대로 찍힌다
        elif gray is not None:                                # 쪽 그림과 맞는가(다른 글자로 바뀌어 그려진 글꼴을 거른다)
            if ok.get(k) is None or ok[k][1] < 3:
                v = _on_page(gray, img, X, Y)
                if v is not None:
                    q = ok.get(k) or (0.0, 0)
                    ok[k] = (max(q[0], v), q[1] + 1)
        out.append((k, {"k": k if key in ("clefF", "segno", "clefG8", "clefG8a", "coda", "fret", "natural", "common", "cut") or (key == "clefG" and size < 0.95) or key.startswith(("flag", "sym:")) or key in _ART_KEYS else None, "code": code_of.get(k), "key": key, "x0": X, "y0": Y, "x1": X + w, "y1": Y + h, "ox": x, "oy": y, "size": size, "score": sc}))
    if gray is not None:
        out = [(k, g) for k, g in out if k in ok and ok[k][0] >= 0.88]
    for k, g in out:                                        # 낮은음자리표와 음표 꼬리는 글꼴마다 달라 윤곽째 옮긴다
        if g.pop("k", None) is not None:
            a = cv2.copyMakeBorder((shape[k][1][0] > 127).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            if g["key"] in ("coda", "fret", "clefG") or g["key"].startswith("sym:"):
                cs, hi = cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                g["holes"] = [[(float(p[0][0] - 1), float(p[0][1] - 1)) for p in cv2.approxPolyDP(c, 0.5, True)]
                              for c, q in zip(cs, hi[0]) if q[3] >= 0 and cv2.contourArea(c) > 4]
            g["poly"] = [[(float(p[0][0] - 1), float(p[0][1] - 1)) for p in cv2.approxPolyDP(c, 0.5, True)]
                         for c in cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) > 4]
    fin = []
    for _k, g in out:
        if g["key"] == "ddot":
            r = g["y1"] - g["y0"]
            fin += [dict(g, key="dot", x1=g["x0"] + r), dict(g, key="dot", x0=g["x1"] - r)]
        else:
            fin.append(g)
    return fin


def _image_pieces(pg, S, H, cx, cy, il):
    """쪽에 박힌 작은 그림들 [(내용 표시, 어두움 그림(쪽 화소 크기), x, y)] — 오선 몇 칸 크기의 것만. 스캔 한 장짜리는 해당 없음."""
    import hashlib
    out, memo = [], {}
    for o in pg.get_objects(filter=(3,), max_depth=6):
        m = o.get_matrix()
        if abs(m.b) + abs(m.c) > 0.01 * (abs(m.a) + abs(m.d)):
            continue
        w, h = abs(m.a) * S, abs(m.d) * S
        if not (0.15 * il <= w <= 5 * il and 0.15 * il <= h <= 8 * il):
            continue
        try:
            a = o.get_bitmap(render=False).to_numpy()
        except Exception:
            continue
        a = a[:, :, :3].mean(2) if a.ndim == 3 else a
        a = a.astype(np.uint8)
        if a.max() <= 1:
            a = a * 255
        h_ = hashlib.md5(a.tobytes()).hexdigest()[:12] + f"{a.shape}"
        q = (h_, int(round(w)), int(round(h)), m.a < 0, m.d < 0)
        if q not in memo:
            b = a[:, ::-1] if m.a < 0 else a
            b = b[::-1] if m.d < 0 else b
            memo[q] = cv2.resize(b, (max(1, q[1]), max(1, q[2])), interpolation=cv2.INTER_AREA if q[1] < a.shape[1] else cv2.INTER_LINEAR)
        out.append((q, memo[q], min(m.e, m.e + m.a) * S - cx, (H - max(m.f, m.f + m.d)) * S - cy))
    if len(out) < 30:
        return []
    fin, cut = [], {}
    for q, a, x, y in out:                                  # [v10.30] 둘레의 빈 여백을 자르고, 한 조각에 든 여러 기호는 나눈다(사랑합니다·겁쟁이)
        if q not in cut:
            b = a > 100
            r, c = np.nonzero(b.any(1))[0], np.nonzero(b.any(0))[0]
            L = []
            if len(r):
                t = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
                L = [(q, t, int(c[0]), int(r[0]))]
                if classify(t, il) is None:
                    n, lab, st, _c = cv2.connectedComponentsWithStats((t > 100).astype(np.uint8), connectivity=8)
                    big = [j for j in range(1, n) if st[j][4] > 0.04 * il * il]
                    if 2 <= len(big) <= 12:
                        S_ = []
                        for j in big:
                            x_, y_, w_, h_ = (int(v) for v in st[j][:4])
                            s = np.where(lab[y_:y_ + h_, x_:x_ + w_] == j, t[y_:y_ + h_, x_:x_ + w_], 0).astype(np.uint8)
                            S_.append((q[:1] + (q[1:], j), s, int(c[0]) + x_, int(r[0]) + y_))
                        ks = [(classify(s[1], il) or ("",))[0] for s in S_]         # 한글 조각('으'의 동그라미 = 온음표)이 섞이지 않게 모두 음표류일 때만
                        if all(k in ("head", "half", "dot", "sharp", "flat", "natural") or k.startswith(("rest4", "rest8", "rest16", "flag", "clef")) for k in ks) and set(ks) != {"dot"}:
                            L = S_
            cut[q] = L
        fin += [(k, t, x + dx, y + dy) for k, t, dx, dy in cut[q]]
    return fin


def _on_page(gray, img, X, Y):
    h, w = img.shape
    xi, yi = int(round(X)), int(round(Y))
    if xi < 1 or yi < 1 or yi + h + 1 > gray.shape[0] or xi + w + 1 > gray.shape[1]:
        return None
    m = img > 160
    if not m.any():
        return None
    return max(float((gray[yi + d:yi + d + h, xi + e:xi + e + w][m] < 170).mean()) for d in (-1, 0, 1) for e in (-1, 0, 1))


def _draw_one(R, doc, f, u, mt, fs, S, il, how=0):
    """글자 하나를 빈 쪽에 그려 (어두움 그림, 기준점에서 왼쪽 끝, 위쪽 끝) — 화소."""
    n = len(doc)
    W = 16.0 * il / S                                       # 오선 16칸 크기의 빈 쪽
    pg = R.FPDFPage_New(doc, n, W, W)
    try:
        t = R.FPDFPageObj_CreateTextObj(doc, f, fs)
        if not t:
            return None
        if how == 0:
            s = ctypes.create_string_buffer((chr(u) + "\0").encode("utf-16-le"))
            R.FPDFText_SetText(t, ctypes.cast(s, ctypes.POINTER(ctypes.c_ushort)))
        else:
            R.FPDFText_SetCharcodes(t, (ctypes.c_uint * 1)(u), 1)
        R.FPDFPageObj_Transform(t, mt[0], mt[1], mt[2], mt[3], W / 2, W / 2)
        R.FPDFPage_InsertObject(pg, t)
        R.FPDFPage_GenerateContent(pg)
        px = int(round(W * S))
        bm = R.FPDFBitmap_Create(px, px, 0)
        R.FPDFBitmap_FillRect(bm, 0, 0, px, px, 0xFFFFFFFF)
        R.FPDF_RenderPageBitmap(bm, pg, 0, 0, px, px, 0, 0)
        st = R.FPDFBitmap_GetStride(bm)
        a = 255 - np.ctypeslib.as_array(ctypes.cast(R.FPDFBitmap_GetBuffer(bm), ctypes.POINTER(ctypes.c_ubyte)), (px, st)).reshape(px, -1, 4)[:, :, 1].copy()
        R.FPDFBitmap_Destroy(bm)
    finally:
        R.FPDF_ClosePage(pg)
        R.FPDFPage_Delete(doc, n)
    yy, xx = np.nonzero(a > 100)
    if not len(yy) or yy.min() == 0 or xx.min() == 0 or yy.max() >= px - 1 or xx.max() >= px - 1:
        return None
    return a[yy.min():yy.max() + 1, xx.min():xx.max() + 1], xx.min() - px / 2.0, yy.min() - px / 2.0


def time_signatures(glyphs, staves):
    """음악 글꼴의 큰 숫자가 오선 위 칸(가운데 1칸째 줄)과 아래 칸(3칸째 줄)에 나란히 선 것 — extract_time_signatures와 같은 꼴.
    staves: [[다섯 줄 y]…]. (기둥 토막·머리의 글자 번호가 '숫자'인 글꼴을 박자표로 읽던 것을 대신한다 — 아시나요: 마디마다 3/2·2/2)"""
    out = []
    ds = [g for g in glyphs if g["key"].startswith("ts")]
    for ys in staves:
        il = (ys[4] - ys[0]) / 4.0
        rows = []
        for yc in (ys[1], ys[3]):
            r = sorted((g for g in ds if abs((g["y0"] + g["y1"]) / 2.0 - yc) < 0.45 * il), key=lambda g: g["x0"])
            nums = []
            for g in r:
                if nums and g["x0"] - nums[-1][-1]["x1"] < 0.45 * il:
                    nums[-1].append(g)
                else:
                    nums.append([g])
            rows.append(nums)
        for a in rows[0]:
            for b in rows[1]:
                ca, cb = (a[0]["x0"] + a[-1]["x1"]) / 2.0, (b[0]["x0"] + b[-1]["x1"]) / 2.0
                if abs(ca - cb) < 0.8 * il:
                    n, d = int("".join(g["key"][2] for g in a)), int("".join(g["key"][2] for g in b))
                    if d in (1, 2, 4, 8, 16) and 1 <= n <= 24:
                        out.append({"beats": n, "beat_type": d, "x0": min(a[0]["x0"], b[0]["x0"]), "x1": max(a[-1]["x1"], b[-1]["x1"]),
                                    "y0": a[0]["y0"], "y1": b[0]["y1"]})
        for g in glyphs:                                   # [v10.20] C·₵도 박자표다 — 빠뜨리면 숫자 박자표만 옳다고 보고 뒤의 C를 지운다(한남자 33마디)
            if g["key"] in ("common", "cut") and abs((g["y0"] + g["y1"]) / 2.0 - ys[2]) < 0.5 * il and g["score"] >= 0.8 \
                    and any(q["key"].startswith("ts") for q in glyphs) \
                    and not any(-0.5 * il < g["x0"] - q["x1"] < 4 * il and abs(q["y0"] - ys[0]) < 1.2 * il for q in out):          # '4/4 C'처럼 나란히 찍힌 것은 숫자 쪽을 따른다(성가 420번)
                out.append({"beats": 4 if g["key"] == "common" else 2, "beat_type": 4 if g["key"] == "common" else 2, "symbol": g["key"],
                            "x0": g["x0"], "x1": g["x1"], "y0": g["y0"], "y1": g["y1"]})
    return out


_REF, _FONTS = {}, []


def _ref_shapes(ch):
    """보통 글꼴들로 그린 이 글자의 모양들."""
    if ch not in _REF:
        from PIL import Image, ImageDraw, ImageFont
        if not _FONTS:
            import glob
            import os
            from score import smufl                       # 앱에 함께 들어 있는 글꼴들(배포판에는 다른 글꼴이 없다)
            for n in sorted(glob.glob(os.path.join(smufl._FONT_DIR, "*.ttf"))):
                try:
                    _FONTS.append(ImageFont.truetype(n, 80))
                except Exception:
                    pass
        r = []
        for f in _FONTS:
            im = Image.new("L", (240, 200), 0)
            ImageDraw.Draw(im).text((60, 40), ch, font=f, fill=255)
            a = np.array(im)
            y, x = np.nonzero(a > 100)
            if len(y):
                a = a[y.min():y.max() + 1, x.min():x.max() + 1]
                r.append((_norm(a), a.shape[1] / a.shape[0]))
        _REF[ch] = r
    return _REF[ch]


def looks_like(a, ch):
    """따로 그린 모양 a가 글자 ch로 보이는 정도(0~1). 견줄 글꼴이 없으면 None."""
    n, asp = _norm(a), a.shape[1] / a.shape[0]
    v = [float(np.corrcoef(n.ravel(), t.ravel())[0, 1]) - 0.5 * max(0.0, abs(np.log(asp / q)) - 0.35) for t, q in _ref_shapes(ch)]
    return max(v) if v else None


def distrusted_fonts(pdf_path, page_index):
    """글자 번호와 모양이 다른 글꼴 이름들(쪽마다 한 번만 잰다)."""
    k = (str(pdf_path), page_index)
    if k not in _CACHE:
        if len(_CACHE) > 64:
            _CACHE.clear()
        try:
            _CACHE[k] = {n for n, v in text_trust(pdf_path, page_index).items() if not v[0]}
        except Exception:
            _CACHE[k] = set()
    return _CACHE[k]


def text_trust(pdf_path, page_index):
    """[v10.10] {글꼴 이름: (믿을까?, 견준 글자 수, 가운데값)} — 글자 번호와 실제 모양이 다른 글꼴(기호 글꼴, 번호를 다시 매긴 글꼴)을 가린다.
    그런 글꼴의 글자를 제목·코드·가사로 옮기면 악보 위에 커다란 'œ'나 'B Cm/BM'이 찍힌다(네버앤딩스토리·아름다운 이별)."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as R
    with _LOCK:
        doc = pdfium.PdfDocument(pdf_path)
        tp = doc[page_index].get_textpage()
        buf, fl, m_ = ctypes.create_string_buffer(256), ctypes.c_int(), R.FS_MATRIX()
        seen, val, low = set(), {}, set()
        for j in range(tp.count_chars()):
            u = R.FPDFText_GetUnicode(tp, j)
            if 0 < u < 32 and R.FPDFText_IsGenerated(tp, j) != 1 and u not in (9, 10, 13):      # [v10.30] 번호를 1번부터 다시 매긴 글꼴
                R.FPDFText_GetFontInfo(tp, j, buf, 256, ctypes.byref(fl))
                low.add(buf.value.decode("latin1", "replace"))
            if not (48 <= u <= 57 or 65 <= u <= 90 or 97 <= u <= 122 or u in (35, 37, 38, 0x153, 0x152)):
                continue
            o = R.FPDFText_GetTextObject(tp, j)
            f = R.FPDFTextObj_GetFont(o) if o else None
            if not f:
                continue
            k = (ctypes.addressof(f.contents), u)
            if k in seen:
                continue
            seen.add(k)
            R.FPDFText_GetFontInfo(tp, j, buf, 256, ctypes.byref(fl))
            name = buf.value.decode("latin1", "replace")
            if len(val.get(name, ())) >= 24 or not R.FPDFText_GetMatrix(tp, j, ctypes.byref(m_)):
                continue
            fs = R.FPDFText_GetFontSize(tp, j)
            h = abs(m_.d * fs) or abs(m_.b * fs)
            if h < 0.5:
                continue
            S = 60.0 / h                                     # 글자 크기에 상관없이 같은 크기로
            a = _draw_one(R, doc, f, u, (m_.a, m_.b, m_.c, m_.d), fs, S, 24.0)
            if a is None or a[0].shape[0] < 6 or a[0].shape[1] < 2:
                continue
            v = looks_like(a[0], chr(u))
            if v is not None:
                val.setdefault(name, []).append(v)
        return {n: (float(np.median(v)) >= (0.45 if len(v) >= 3 else 0.35), len(v), round(float(np.median(v)), 2)) for n, v in val.items() if n not in low} | {n: (False, 0, 0.0) for n in low}


def from_pdf(meta, staves):
    """한 쪽의 음악 글꼴 기호들. meta = {pdf, page, dpi, x0, y0}(attach_pdf_text와 같음), staves = 오선 줄 y들(다섯씩)."""
    import pypdfium2 as pdfium
    if len(staves) < 5:
        return []
    il = float(np.median([(staves[i + 4] - staves[i]) / 4.0 for i in range(0, len(staves) - 4, 5)]))
    g = np.array(pdfium.PdfDocument(meta["pdf"])[meta["page"]].render(scale=meta["dpi"] / 72.0).to_pil().convert("L"))
    g = g[int(meta["y0"]):, int(meta["x0"]):]
    return read_page(meta["pdf"], meta["page"], meta["dpi"], meta["x0"], meta["y0"], il, g)


_LETTER = {"tup3": "s", "fermata": "y", "segno": "x", "coda": "w"}


def as_letters(glyphs):
    """예전 소비자(marks_from_pdf·signs_from_pdf)가 쓰는 꼴 [(글자, x0, y0, x1, y1)]."""
    return [(_LETTER[g["key"]], g["x0"], g["y0"], g["x1"], g["y1"]) for g in glyphs if g["key"] in _LETTER]
