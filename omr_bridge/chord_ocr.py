# omr_bridge/chord_ocr.py
# ---------------------------------------------------------------------------
# [v3.20] 그림 악보(JPG·스캔 PDF)의 기타 코드 읽기.
# PDF 글자 층이 없으면 코드 글자는 그림뿐이다. Audiveris 글자 인식을 켜도 시험 그림의 코드 12개 중 1개만
# 코드로 나와(나머지는 쪼개지거나 빠짐) 쓸 수 없었다 → 직접 찾는다:
#   ① 보표마다 맨 윗줄 5칸 위 ~ 0.3칸 위 띠를 자르고, 이미 아는 기호(머리·기둥·빔·쉼표·이음줄 자리)를 하얗게 지운다
#   ② 남은 잉크가 거의 없으면 건너뛴다(대부분의 띠 — 속도)
#   ③ Tesseract(이 PC에 있을 때) 두 가지 방식(블록·흩어진 글자)으로 읽어 단어 상자를 얻고
#   ④ 근음이 대문자이고 코드 문법에 맞으며 확신도 60 이상·글자 높이가 칸 크기에 맞는 것만 코드로.
# 결과는 PDF 글자와 같은 꼴({text, x0, x1, y}, 그 페이지 그림 좌표)로 돌려 page_builder.attach_pdf_chords가 붙인다.
# ---------------------------------------------------------------------------
import os
import re
import subprocess
import tempfile

import cv2
import numpy as np


def _mask_known(gray, score, y0, y1, il):
    """띠 안의 알고 있는 기호를 하얗게."""
    g = gray.copy()
    H, W = g.shape[:2]

    def white(x0, ya, x1, yb):
        ya, yb = int(max(y0, ya)) - y0, int(min(y1, yb)) - y0
        x0, x1 = int(max(0, x0)), int(min(W, x1))
        if yb > ya and x1 > x0:
            g[ya:yb, x0:x1] = 255
    for m in score.measures:
        for e in m.elements:
            if e.src_bbox:
                bx, by, bw, bh = e.src_bbox
                white(bx - 2, by - 2, bx + bw + 2, by + bh + 2)
            st = getattr(e, "src_stem", None)
            if st:
                white(st[0] - 3, st[1] - 2, st[0] + 3, st[2] + 2)
            for bm in (getattr(e, "src_beams", None) or []):
                try:
                    bx1, by1, bx2, by2, bh = bm[:5]
                    white(min(bx1, bx2) - 2, min(by1, by2) - bh - 0.2 * il, max(bx1, bx2) + 2,
                          max(by1, by2) + bh + 0.2 * il)
                except Exception:
                    pass
    return g


def _ocr(img, exe, tdir, psm):
    """[v4.60] 그림은 파일 대신 표준 입력(stdin)으로 넘긴다. 예전에는 임시 폴더에 PNG를 cv2.imwrite로 썼는데,
    Windows에서 사용자 이름(임시 폴더 경로)에 한글이 있으면 cv2.imwrite가 조용히 실패해 코드가 하나도 안 읽혔다."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return []
    try:
        r = subprocess.run([exe, "stdin", "stdout", "--psm", psm, "--tessdata-dir", tdir, "-l", "eng",
                            "-c", "tessedit_create_tsv=1"], input=buf.tobytes(), capture_output=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        return []
    r.stdout = (r.stdout or b"").decode("utf-8", errors="replace")
    out = []
    for ln in (r.stdout or "").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) < 12 or not f[11].strip():
            continue
        try:
            out.append((f[11].strip(), int(f[6]), int(f[7]), int(f[8]), int(f[9]), float(f[10])))
        except ValueError:
            continue
    return out


MIN_CONF = 75            # 진짜 코드 76~92(시험 그림), 거짓(가사·꾸밈음 조각)은 그 아래가 대부분
_FIX = (("♯", "#"), ("♭", "b"), ("|", "/"), ("l/", "/"), ("\\", "/"))


def _normalize(t):
    t = t.strip(".,;:'\"`")
    for a, b in _FIX:
        t = t.replace(a, b)
    return t


def find_chords(gray, score, staff_groups, il, tess, scale=1.0):
    """gray: 그 페이지 그림(인식 좌표 = gray 좌표 × scale). 반환: [{text, x0, x1, y, kind:'text'}] (인식 좌표)."""
    from score import chords as _ch
    if not tess:
        return []
    exe, tdir = tess
    H, W = gray.shape[:2]
    items = []
    for line, grp in (staff_groups or {}).items():
        # 그 줄 맨 위 보표 위만 — 아래 보표 위 띠에는 윗보표의 가사가 있다(교회: 한글 가사를 'Co'로 읽음)
        notes_x = [e.src_bbox[0] for m in score.measures if m.system == line for e in m.elements
                   if e.src_bbox and e.staff_no == 1]
        x_min = (min(notes_x) - 1.5 * ((grp[0][4] - grp[0][0]) / 4.0)) / scale if notes_x and grp else 0
        for ys in grp[:1]:
            top = ys[0] / scale
            sil = (ys[4] - ys[0]) / 4.0 / scale
            y0, y1 = int(max(0, top - 5.0 * sil)), int(max(0, top - 0.3 * sil))
            if y1 - y0 < 2 * sil:
                continue
            band = gray[y0:y1]
            band = _mask_known(band, _ScaledScore(score, scale), y0, y1, sil)
            ink = (band < 140).mean()
            if ink < 0.002:
                continue                                 # 글자가 없는 띠
            words = {}
            for psm in ("6", "11"):
                for t, x, y, w, h, cf in _ocr(band, exe, tdir, psm):
                    t = _normalize(t)
                    if cf < MIN_CONF or not t or not t[0].isupper() or not _ch.is_chord_text(t):
                        continue
                    if x + w < x_min:                    # 줄 머리(마디 번호·음자리표·조표)
                        continue
                    if not (0.8 * sil <= h <= 2.6 * sil):
                        continue
                    k = int((x + w / 2.0) // (1.5 * sil))
                    old = words.get(k)
                    if old is None or cf > old[5]:
                        words[k] = (t, x, y, w, h, cf)
            for t, x, y, w, h, cf in words.values():
                try:                                     # [v10.30] 글자 모양으로 한 번 더 — ♭이 빠지거나 앞부분만 읽힌 이름을 바로잡는다
                    from .chord_shapes import read as _rd
                    r = _rd(gray, (x, y0 + y, x + w, y0 + y + h), sil, 9.0)
                except Exception:
                    r = None
                if r and r[1] >= 0.8 and r[0][0] == t[0] and r[0] != t and (len(r[0]) > len(t) or cf < 80):
                    t, x, y, w, h = r[0], r[2][0], r[2][1] - y0, r[2][2] - r[2][0], r[2][3] - r[2][1]
                items.append({"text": t, "kind": "text", "x0": (x) * scale, "x1": (x + w) * scale,
                              "y": (y0 + y + h / 2.0) * scale, "h": h * scale, "src": "ocr"})
    return items


def find_text_boxes(gray, score, staff_groups, il):
    """[v8.32] 글자 인식 도구(Tesseract)가 없는 PC: 코드 이름·빠르기 글자(♩=80) 같은 그림 글자를 읽지는 못하지만,
    '글자가 있는 자리'는 모양으로 찾을 수 있다 — 오인식 표시·일괄 검증에서 음악 기호의 미인식으로 세지 않게(제1원칙:
    오인식 표시는 음악 기호에만). 보표 맨 윗줄 5칸 위 ~ 0.3칸 위 띠에서 아는 기호를 지운 뒤, 글자만 한 조각(키 0.5~2.6칸)을
    가로로 0.9칸 안이면 한 낱말로 묶는다. 한 조각짜리 낱말은 글자 비율(폭/키 0.35~1.3)일 때만 — 늘임표·악센트처럼 납작한
    기호는 글자로 보지 않는다. 반환: [{x0, x1, y(가운데), h}] (gray 좌표)."""
    out = []
    if gray is None:
        return out
    H, W = gray.shape[:2]
    for line, grp in (staff_groups or {}).items():
        if not grp:
            continue
        ys = grp[0]
        sil = (ys[4] - ys[0]) / 4.0
        if sil <= 2:
            continue
        notes_x = [e.src_bbox[0] for m in score.measures if m.system == line for e in m.elements
                   if e.src_bbox and e.staff_no == 1]
        x_min = (min(notes_x) - 1.5 * sil) if notes_x else 0
        y0, y1 = int(max(0, ys[0] - 5.0 * sil)), int(max(0, ys[0] - 0.3 * sil))
        if y1 - y0 < 2 * sil:
            continue
        band = _mask_known(gray[y0:y1], score, y0, y1, sil)
        bw_ = (band < 140).astype(np.uint8)
        if bw_.mean() < 0.002:
            continue
        n, lab, st, _c = cv2.connectedComponentsWithStats(bw_, connectivity=8)
        comps = []
        for j in range(1, n):
            x, y, w, h, ar = (int(v) for v in st[j])
            if ar < 4 or w > 3.5 * sil or x + w < x_min:
                continue
            if h > 2.6 * sil and not (h <= 3.8 * sil and w <= 1.3 * sil):
                continue                                  # (빠르기 글자의 ♩처럼 좁고 긴 것은 3.8칸까지)
            comps.append([x, y, w, h])
        comps.sort()
        # 납작한 호(늘임표의 활 등 — 폭이 키의 1.7배 넘는 0.5칸 이상 덩어리)는 글자가 아니다: 그 덩어리가 낀 낱말은 버린다
        arcs_ = [c for c in comps if c[3] >= 0.5 * sil and c[2] >= 1.7 * c[3]]
        words = []
        for c in comps:
            if words:
                wx0, wy0, wx1, wy1, k = words[-1]
                if c[0] - wx1 <= 0.9 * sil and c[1] < wy1 + 0.3 * sil and c[1] + c[3] > wy0 - 0.3 * sil:
                    words[-1] = [wx0, min(wy0, c[1]), max(wx1, c[0] + c[2]), max(wy1, c[1] + c[3]), k + 1]
                    continue
            words.append([c[0], c[1], c[0] + c[2], c[1] + c[3], 1])
        for wx0, wy0, wx1, wy1, k in words:
            ww, wh = wx1 - wx0, wy1 - wy0
            if not (0.5 * sil <= wh <= 3.8 * sil) or ww < 0.4 * sil:
                continue
            if k == 1 and not (0.35 <= ww / max(1, wh) <= 1.3):
                continue
            if any(wx0 <= c[0] and c[0] + c[2] <= wx1 and wy0 <= c[1] and c[1] + c[3] <= wy1 for c in arcs_):
                continue
            # '=' (짧고 얇은 가로 막대 둘이 위아래로) 가 든 낱말은 빠르기 글자(♩=80) — 확실한 글자
            inw = [c for c in comps if wx0 <= c[0] and c[0] + c[2] <= wx1 and wy0 <= c[1] and c[1] + c[3] <= wy1]
            bars = [c for c in inw if 0.3 * sil <= c[2] <= 1.4 * sil and c[3] <= 0.3 * sil]
            eq = any(abs(p_[0] - q_[0]) <= 0.3 * sil and 0.15 * sil <= q_[1] - p_[1] <= 0.8 * sil
                     for p_ in bars for q_ in bars if q_ is not p_)
            out.append({"x0": float(wx0), "x1": float(wx1), "y": float(y0 + (wy0 + wy1) / 2.0), "h": float(wh),
                        "tempo": bool(eq)})
    return out


class _ScaledScore:
    """인식 좌표의 악보 기하를 그림 좌표로(배율이 1이 아닐 때)."""

    def __init__(self, score, scale):
        self._s, self._k = score, scale

    @property
    def measures(self):
        if self._k == 1.0:
            return self._s.measures
        k = self._k
        out = []
        for m in self._s.measures:
            els = []
            for e in m.elements:
                class _E:
                    pass
                x = _E()
                x.src_bbox = tuple(v / k for v in e.src_bbox) if e.src_bbox else None
                st = getattr(e, "src_stem", None)
                x.src_stem = tuple(v / k for v in st) if st else None
                x.src_beams = [tuple(v / k for v in bm[:5]) for bm in (getattr(e, "src_beams", None) or [])]
                els.append(x)

            class _M:
                pass
            mm = _M()
            mm.elements = els
            out.append(mm)
        return out


# ───────────────────────────── [v9.40] 그림 글자 지시어·한 글자 코드·세뇨/코다
# 내부 키 → 화면 표기. 이동 기호(NAV)는 measure.nav에, 나머지는 보통 글자로 원본 자리에 그린다.
NAV_TEXT = {"dc": "D.C.", "ds": "D.S.", "fine": "Fine", "dc_al_fine": "D.C. al Fine", "dc_al_coda": "D.C. al Coda",
            "ds_al_fine": "D.S. al Fine", "ds_al_coda": "D.S. al Coda", "to_coda": "To Coda", "coda": "Coda"}
WORD_TEXT = {"rit": "rit.", "rall": "rall.", "dim": "dim.", "cresc": "cresc.", "decresc": "decresc.",
             "accel": "accel.", "a_tempo": "a tempo", "molto_rit": "molto rit.", "poco_rit": "poco rit.",
             "poco_a_poco": "poco a poco", "ritard": "ritard.", "riten": "riten.", "allarg": "allarg.",
             "al_fine": "al Fine", "al_coda": "al Coda",      # 'D.C.'과 떨어져 읽힌 뒷부분 — attach_nav가 합친다
             "espress": "espress.", "dolce": "dolce", "legato": "legato", "cantabile": "cantabile",
             "dss": "D.S.S.", "dsss": "D.S.S.S."}      # [v10.30] 겹세뇨·세 겹 세뇨로 돌아가라는 말(고해·I Believe) — 글자로만 그린다


def _key_letters(t):
    return "".join(ch for ch in (t or "").lower() if ch.isalpha())


_LETTERS = {_key_letters(v): k for k, v in list(NAV_TEXT.items()) + list(WORD_TEXT.items())}


def nav_key(text):
    """글자 → 이동 기호 내부 키(없으면 None). 'D.S. al Fine'·'D. C.'·'To Coda' 등."""
    k = _LETTERS.get(_key_letters(text))
    return k if k in NAV_TEXT else None


def word_key(text):
    """그림에서 읽은 글자 → 지시어 내부 키. 짧은 것(rit·dim·dc·ds)은 정확히 맞을 때만, 긴 것은 0.8 이상 닮으면."""
    import difflib
    raw = (text or "").strip()
    t = _key_letters(raw)
    if len(t) < 2:
        return None
    if t in _LETTERS:
        k = _LETTERS[t]
        if k in ("dc", "ds", "dss", "dsss") and not ("D" in raw and any(c in raw for c in "CS")):
            return None                                  # 소문자 'dc'·'ds'는 가사 조각
        return k
    best = max(((difflib.SequenceMatcher(None, t, q).ratio(), q) for q in _LETTERS), default=(0, ""))
    return _LETTERS[best[1]] if best[0] >= 0.8 and len(best[1]) >= 4 and len(t) >= 4 else None


def attach_nav(score, items, staff_groups, il):
    """[v9.40] 글자로만 그려지던 Fine·D.C.·D.S.·To Coda·Coda를 마디의 이동 기호(measure.nav)로도 등록한다 — 재생
    순서와 MusicXML이 이것을 쓴다. 'D.S.' 옆 'al Fine'처럼 나뉜 글자는 합친다. 글자는 이미 그려지므로 text_drawn 표시.
    반환 [(마디 번호, 내부 키)]."""
    its = sorted([dict(i) for i in items if (i.get("text") or "").strip() and i.get("x0") is not None],
                 key=lambda i: (round(i["y"] / max(1.0, il)), i["x0"]))
    used, done = set(), []
    for a, it in enumerate(its):
        if a in used:
            continue
        txt, x0, x1 = it["text"].strip(), it["x0"], it["x1"]
        for b in range(len(its)):
            q = its[b]
            if b != a and b not in used and abs(q["y"] - it["y"]) <= 0.6 * il and -0.3 * il <= q["x0"] - x1 <= 3.5 * il \
                    and nav_key(txt + " " + q["text"]):
                txt, x1 = txt + " " + q["text"].strip(), q["x1"]
                used.add(b)
        k = nav_key(txt)
        if not k:
            continue
        cx, cy = (x0 + x1) / 2.0, it["y"]
        best = None
        for line, grp in (staff_groups or {}).items():
            top, bot = grp[0][0], grp[-1][4]
            gap = top - cy if cy < top else cy - bot if cy > bot else 0.0
            if gap <= 9.0 * il and (best is None or gap < best[0]):
                best = (gap, line)
        if best is None:
            continue
        ms = [m for m in score.measures if m.system == best[1] and getattr(m, "_src_bounds", None)]
        if not ms:
            continue
        at_start = k == "coda"
        m = None
        for q in ms:
            lo, hi = q._src_bounds[:2]
            if lo <= cx < hi:
                m = q
                if not at_start and cx - lo < 2.0 * il:      # 마디선에 가운데를 맞춘 글자는 앞 마디 끝의 것
                    m = next((p for p in ms if p.number == q.number - 1), q)
        if m is None:
            m = ms[-1] if cx >= ms[-1]._src_bounds[0] else ms[0]
        nav = list(getattr(m, "nav", None) or [])
        if any(n["kind"] == k for n in nav):
            continue
        m.nav = nav + [{"kind": k, "x": cx, "y": cy, "text_drawn": True}]
        done.append((m.number, k))
    return done


def _word_boxes(gray, score, staff_groups, il0, covered):
    """보표 위아래 6칸 띠에서 아는 기호·읽은 글자를 뺀 잉크를 낱말로 묶는다. [(x0,y0,x1,y1, 조각들, 위?, 줄)]"""
    H, W = gray.shape[:2]
    lines = sorted(staff_groups or {})
    out = []
    for li, line in enumerate(lines):
        grp = staff_groups[line]
        il = (grp[0][4] - grp[0][0]) / 4.0
        if il < 8:
            continue
        ptop, pbot = grp[0][0], grp[-1][4]
        ntop = staff_groups[lines[li + 1]][0][0] if li + 1 < len(lines) else H
        pb = staff_groups[lines[li - 1]][-1][4] if li else 0
        # [v9.60] 큰보표 안 보표 사이(그대를 사랑해 32마디 dim.)도 — 코드·세뇨는 찾지 않는 '아래' 띠로
        mids = [(False, a_[4] + 0.4 * il, b_[0] - 0.4 * il) for a_, b_ in zip(grp, grp[1:])]
        for above, y0, y1 in [(True, max(pb + 0.4 * il, ptop - (7.6 if pb + 7.0 * il < ptop - 7.6 * il else 6.0) * il), ptop - 0.3 * il),
                              (False, pbot + 0.15 * il, min(ntop - 0.4 * il, pbot + 6.0 * il))] + mids:
            y0, y1 = int(max(0, y0)), int(min(H, y1))
            if y1 - y0 < 1.5 * il:
                continue
            band = _mask_known(gray[y0:y1], score, y0, y1, il)
            cov_ = np.zeros(band.shape[:2], bool)
            for bx0, by0, bx1, by1 in covered:
                ya, yb = int(max(0, by0 - y0)), int(min(y1 - y0, by1 - y0))
                if yb > ya:
                    cov_[ya:yb, int(max(0, bx0)):int(min(W, bx1))] = True
            if cov_.any():
                # [v10.0] 옆 기호(f) 상자에 가장자리만 걸친 글자는 통째로 남긴다(중학생의 꿈 13마디: 'f' 옆 C의 왼쪽이 잘려 못 읽음)
                n_, l_, s_, _c = cv2.connectedComponentsWithStats((band < 140).astype(np.uint8), connectivity=8)
                in_ = np.bincount(l_[cov_], minlength=n_)

                def edge_(j):
                    """덮인 부분이 글자 너비의 0.3 이하인 가장자리뿐인가 — [v10.1] C는 왼쪽 세로획이 가장자리라 넓이로는 0.3을 넘는다"""
                    x_, y_, w_, h_ = (int(v) for v in s_[j][:4])
                    q_ = np.nonzero((cov_[y_:y_ + h_, x_:x_ + w_] & (l_[y_:y_ + h_, x_:x_ + w_] == j)).any(axis=0))[0]
                    return len(q_) > 0 and q_[-1] - q_[0] + 1 <= 0.3 * w_ and (q_[0] == 0 or q_[-1] == w_ - 1)
                keep_ = [j for j in range(1, n_) if 0 < in_[j] < 0.5 * s_[j][4] and 0.8 * il <= s_[j][3] <= 1.9 * il
                         and 0.5 * il <= s_[j][2] <= 1.5 * il and (in_[j] < 0.25 * s_[j][4] or edge_(j))]                 # (큰 ff까지 남기면 옆의 코다와 한 묶음이 된다)
                if keep_:
                    cov_ &= ~np.isin(l_, keep_)
                band[cov_] = 255
            n, _lab, st, _c = cv2.connectedComponentsWithStats((band < 140).astype(np.uint8), connectivity=8)
            cs = [tuple(int(v) for v in st[j][:4]) for j in range(1, n)
                  if 0.12 * il <= st[j][3] <= 4.2 * il and st[j][2] <= 4.5 * il and st[j][4] >= 0.01 * il * il
                  and st[j][1] > 0 and st[j][1] + st[j][3] < band.shape[0]]
            cs.sort()
            groups = []
            for c in cs:
                for g in groups:
                    gx1 = max(q[0] + q[2] for q in g)
                    gy0, gy1 = min(q[1] for q in g), max(q[1] + q[3] for q in g)
                    if -2.0 * il <= c[0] - gx1 <= 0.75 * il and min(gy1, c[1] + c[3]) - max(gy0, c[1]) > -0.15 * il:
                        g.append(c)
                        break
                else:
                    groups.append([c])
            # [v9.44] 'D.S.'·코드 글자에 바로 붙은 세뇨(성가 284·497번): 세로로 겹치는 조각 묶음이 정사각형~세로 모양이고
            # 키가 2.4칸을 넘으면 따로 떼어 둔다(모양은 find_words가 견준다)
            if above:
                for g in list(groups):
                    big = [q for q in g if q[3] >= 2.0 * il]
                    for q in big:
                        near = [r for r in g if r[0] + r[2] > q[0] - 0.35 * il and r[0] < q[0] + q[2] + 0.35 * il
                                and r[1] >= q[1] - 0.2 * il and r[1] + r[3] <= q[1] + q[3] + 0.2 * il
                                and (r is q or r[3] <= 0.6 * il)]
                        if len(near) >= 2 and len(near) < len(g):
                            groups.append(near)
                            rest_ = [r for r in g if r not in near]
                            groups[groups.index(g)] = rest_
                            break
            if above:
                # [v10.0] 셈여림 f·p 바로 옆에 붙은 한 글자 코드('f C' — 중학생의 꿈 13마디)는 떼어 따로 읽는다
                from omr_bridge import brush
                for g in list(groups):
                    if len(g) != 2:
                        continue
                    d_, c_ = sorted(g)
                    if not (1.2 * il <= d_[3] <= 2.9 * il and 0.8 * il <= c_[3] <= 2.0 * il and 0.45 * c_[3] <= c_[2] <= 1.3 * c_[3]):
                        continue
                    win_ = _lab[d_[1]:d_[1] + d_[3], d_[0]:d_[0] + d_[2]]
                    sc_ = brush.match_templates(win_ == np.bincount(win_[win_ > 0]).argmax(), il)
                    if max(sc_.get("dyn:f", 0.0), sc_.get("dyn:p", 0.0)) >= 0.72:
                        groups[groups.index(g)] = [d_]
                        groups.append([c_])
            for g in groups:
                gx0, gy0 = min(q[0] for q in g), min(q[1] for q in g)
                gx1, gy1 = max(q[0] + q[2] for q in g), max(q[1] + q[3] for q in g)
                if 0.7 * il <= gy1 - gy0 <= 4.4 * il and 0.5 * il <= gx1 - gx0 <= 16 * il:
                    out.append((gx0, y0 + gy0, gx1, y0 + gy1, len(g), above, line, il))
    return out


def _ocr_lines(crops, exe, tdir):
    """낱말 그림 여러 개를 한 장에 한 줄씩 세워 Tesseract를 한 번만 부른다. [(글자, 확신도)]"""
    if not crops:
        return []
    HH, pitch = 46, 96
    ims = []
    for c in crops:
        h, w = c.shape[:2]
        f = HH / float(h)
        ims.append(cv2.resize(c, (max(8, int(w * f)), HH), interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA))
    page = np.full((pitch * len(ims) + 40, max(i.shape[1] for i in ims) + 80), 255, np.uint8)
    for k, i in enumerate(ims):
        page[20 + k * pitch + 25:20 + k * pitch + 25 + HH, 40:40 + i.shape[1]] = i
    res = [["", []] for _ in ims]
    for t, x, y, w, h, cf in _ocr(page, exe, tdir, "6"):
        k = int((y + h / 2.0 - 20) // pitch)
        if 0 <= k < len(res):
            res[k][0] = (res[k][0] + " " + t).strip()
            res[k][1].append(cf)
    return [(t, (sum(c) / len(c)) if c else 0.0) for t, c in res]


_SYN = {}


def _syn_scores(ink):
    """[v10.0] 홀로 선 글자 하나를 글꼴로 그린 A~G와 견준 닮음 {글자: 0~1}."""
    from omr_bridge import brush
    from PIL import Image, ImageDraw
    from score.render import _font_chord_w, _font_times
    if not _SYN:
        for f in (_font_chord_w(200, False), _font_chord_w(200, True), _font_times(200, "times-bi"), _font_times(200, "times-b")):
            for ch in "ABCDEFG" if f is not None else "":
                im = Image.new("L", (340, 340), 0)
                ImageDraw.Draw(im).text((70, 250), ch, font=f, fill=255, anchor="ls")
                t = brush._trim(np.array(im) > 127)
                if t is not None:
                    _SYN.setdefault(ch, []).append(t.astype(np.uint8))
    h, w = ink.shape[:2]
    out = {}
    for ch, ts in _SYN.items():
        for t in ts:
            if 0.75 <= (w / float(h)) / (t.shape[1] / float(t.shape[0])) <= 1.33:
                v = cv2.resize(t, (max(2, int(round(t.shape[1] * h / float(t.shape[0])))), h), interpolation=cv2.INTER_AREA) > 0
                out[ch] = max(out.get(ch, 0.0), float(brush._iou_centered(ink, v)))
    return out


def _syn_ok(ink, q):
    """한 글자 q가 고딕 글꼴 모양과 가장 잘 맞나(0.7 이상, 둘째보다 0.04 이상)."""
    s = sorted(((v, k) for k, v in _syn_scores(ink).items()), reverse=True)
    return bool(s) and s[0][1] == q and s[0][0] >= 0.7 and (len(s) < 2 or s[0][0] - s[1][0] >= 0.04)


def _is_coda(ink, il):
    """코다: 한 덩어리, 속에 비슷한 크기의 빈 칸 넷이 2×2로 있고, 십자 끝이 고리 밖으로 나가 네 귀퉁이는 비어 있다."""
    h, w = ink.shape
    a = cv2.copyMakeBorder(ink.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    n, _l, st, _c = cv2.connectedComponentsWithStats(a, connectivity=8)
    if n < 2 or max(int(s[4]) for s in st[1:]) < 0.97 * int(a.sum()):
        return False
    k, _l, st, c = cv2.connectedComponentsWithStats(1 - a, connectivity=4)
    hs = [(int(st[j][4]), c[j][0] / w, c[j][1] / h) for j in range(1, k) if st[j][0] > 0 and st[j][1] > 0 and st[j][4] > 0.02 * il * il]
    if len(hs) != 4 or max(q[0] for q in hs) > 2.2 * min(q[0] for q in hs):
        return False
    if {(q[1] > 0.5, q[2] > 0.5) for q in hs} != {(False, False), (False, True), (True, False), (True, True)}:
        return False
    ch, cw = max(1, int(0.1 * h)), max(1, int(0.12 * w))
    return not (ink[:ch, :cw].any() or ink[:ch, -cw:].any() or ink[-ch:, :cw].any() or ink[-ch:, -cw:].any())


def find_codas(gray, staff_groups):
    """[v10.20] 첫 보표 위의 코다들 — 코드 이름이나 볼타 글자와 한 낱말로 묶여도 놓치지 않게 짜임(빈 칸 넷)만으로 찾는다. 나란한 둘은 둘로."""
    H, W = gray.shape[:2]
    out = []
    lines = sorted(staff_groups or {})
    for i, line in enumerate(lines):
        grp = staff_groups[line]
        if not grp:
            continue
        il = (grp[0][4] - grp[0][0]) / 4.0
        up = staff_groups[lines[i - 1]][-1][4] + 0.5 * il if i and staff_groups[lines[i - 1]] else 0
        y0, y1 = int(max(up, grp[0][0] - 10 * il, 0)), int(max(0, grp[0][0] - 0.2 * il))
        if y1 - y0 < 2.5 * il:
            continue
        n, lab, st, _c = cv2.connectedComponentsWithStats((gray[y0:y1] < 140).astype(np.uint8), connectivity=8)
        for j in range(1, n):
            x, y, w, h, ar = (int(v) for v in st[j])
            if not (2.2 * il <= h <= 4.8 * il and 1.2 * il <= w <= 9 * il) or ar > 0.6 * w * h:
                continue
            m = lab[y:y + h, x:x + w] == j
            parts = [(0, w)]
            if w > 1.25 * h:
                a, b = int(0.4 * w), max(int(0.4 * w) + 1, int(0.6 * w))
                c = a + int(np.argmin(m[:, a:b].sum(0)))
                parts = [(0, c), (c + 1, w)]
            got = []
            for a, b in parts:
                s = m[:, a:b]
                n_, l_, s_, _d = cv2.connectedComponentsWithStats(s.astype(np.uint8), connectivity=8)
                if n_ < 2:
                    break
                k = 1 + int(np.argmax(s_[1:, 4]))
                xx, yy, ww, hh = (int(v) for v in s_[k][:4])
                if not _is_coda(l_[yy:yy + hh, xx:xx + ww] == k, il):
                    break
                q = cv2.copyMakeBorder((l_[yy:yy + hh, xx:xx + ww] == k).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                cs, hi = cv2.findContours(q, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                pts = [[(float(p[0][0] - 1 - ww / 2.0), float(p[0][1] - 1 - hh / 2.0)) for p in cv2.approxPolyDP(c, 0.5, True)] for c in cs]
                got.append({"kind": "coda", "x": x + a + xx + ww / 2.0, "y": y0 + y + yy + hh / 2.0, "h": float(hh), "line": line, "score": 1.0, "exact": True,
                            "poly": [p for p, r in zip(pts, hi[0]) if r[3] < 0 and len(p) >= 3], "holes": [p for p, r in zip(pts, hi[0]) if r[3] >= 0 and len(p) >= 3]})
            if len(got) == len(parts):
                out += got
    return out


def find_words(gray, score, staff_groups, tess, covered, chord_boxes, max_words=110, ds_boxes=()):
    """[v9.40] 그림으로만 찍힌 지시어(Fine·D.C.·rit. 등), 빠진 코드 이름(한 글자 C·F·G 포함), 세뇨·코다 기호.
    covered: 이미 읽은 글자 상자들, chord_boxes: [(글자, x0, y0, x1, y1)] 이미 읽은 코드(한 글자 코드의 본보기).
    반환 (words, chords, symbols): words [{key, text, x0, x1, y, h}], chords [{text, …}], symbols [{kind, x, y, h}]."""
    from omr_bridge import brush
    from score import chords as _ch
    il0 = 20.0
    boxes = _word_boxes(gray, score, staff_groups, il0, covered)
    words, chords, syms = [], [], []
    left = []
    for b in boxes:
        x0, y0, x1, y1, n, above, line, il = b
        w, h = x1 - x0, y1 - y0
        # 세뇨·코다: 거의 정사각형~세로로 길쭉, 2~4.2칸
        if above and 1.9 * il <= h <= 4.3 * il and 0.55 <= w / float(h) <= 1.25:
            ink = gray[y0:y1, x0:x1] < 140
            if _is_coda(ink, il):                          # [v10.10] 글꼴마다 갸름한 정도가 달라도 짜임은 같다
                syms.append({"kind": "coda", "x": (x0 + x1) / 2.0, "y": (y0 + y1) / 2.0, "h": float(h), "line": line, "score": 1.0})
                continue
            best = (0.0, None)
            for kind, cp in (("segno", "\uE047"), ("coda", "\uE048")):
                for f in np.arange(0.6, 1.45, 0.05):
                    t = brush._template(cp, 4 * il * float(f))
                    if t is None or not (0.85 <= t.shape[0] / float(h) <= 1.18):
                        continue
                    v = brush._iou_centered(ink, t)
                    if v > best[0]:
                        best = (v, kind)
            # 세뇨는 진짜도 0.66~0.70(획이 가늘어 어긋남) — 가사 한글('월' 0.67)과 가르려고 키 2.4칸 이상만
            ds_ = any(-0.6 * il <= x0 - q[2] <= 1.2 * il and min(y1, q[3]) - max(y0, q[1]) > 0.4 * h for q in ds_boxes)
            if (best[1] == "segno" and best[0] >= (0.52 if ds_ else 0.55 if n == 3 and h >= 2.6 * il else 0.62) and h >= 2.4 * il and n >= 2) \
                    or (best[1] == "coda" and best[0] >= 0.7):      # 셈여림 ff가 코다와 0.61
                syms.append({"kind": best[1], "x": (x0 + x1) / 2.0, "y": (y0 + y1) / 2.0, "h": float(h), "line": line,
                             "score": round(float(best[0]), 2)})
                continue
        if above and 1.9 * il <= h <= 4.3 * il and 1.25 < w / float(h) <= 2.8:      # [v10.20] 나란한 코다 둘(정말 사랑했을까 53마디)
            ink = gray[y0:y1, x0:x1] < 140
            q0, q1 = int(0.4 * w), max(int(0.4 * w) + 1, int(0.6 * w))
            cut = q0 + int(np.argmin(ink[:, q0:q1].sum(0)))
            both = []
            for a_, b_ in ((0, cut), (cut + 1, w)):
                sub = ink[:, a_:b_]
                n_, l_, s_, _c = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
                if n_ < 2:
                    break
                j = 1 + int(np.argmax(s_[1:, 4]))
                xx, yy, ww, hh = (int(v) for v in s_[j][:4])
                if not _is_coda(l_[yy:yy + hh, xx:xx + ww] == j, il):
                    break
                both.append({"kind": "coda", "x": x0 + a_ + xx + ww / 2.0, "y": y0 + yy + hh / 2.0, "h": float(hh), "line": line, "score": 1.0, "exact": True})
            if len(both) == 2:
                syms.extend(both)
                continue
        if 0.7 * il <= h <= 2.9 * il:
            left.append(b)
    # 한 글자 코드: 같은 쪽에서 이미 읽은 코드의 첫 글자 모양과 견준다
    tpl = {}
    for txt, cx0, cy0, cx1, cy1 in chord_boxes:
        a = gray[int(max(0, cy0)):int(cy1), int(max(0, cx0)):int(cx1)] < 140
        if a.size == 0 or not a.any():
            continue
        n, lab, st, _c = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8)
        js = sorted((st[j][0], j) for j in range(1, n) if st[j][3] >= 0.6 * a.shape[0])
        if js:
            j = js[0][1]
            tpl.setdefault(txt[0], []).append((lab[st[j][1]:st[j][1] + st[j][3], st[j][0]:st[j][0] + st[j][2]] == j))
    hs = sorted(t.shape[0] for v in tpl.values() for t in v)
    # 코드 줄의 높이(보표 맨 윗줄에서 몇 칸 위) — 앞 줄 가사 조각을 코드로 읽지 않게
    tops = {ln: g[0][0] for ln, g in (staff_groups or {}).items()}
    offs = []
    for _t, _a, cy0, _b, cy1 in chord_boxes:
        cy = (cy0 + cy1) / 2.0
        d = [tp - cy for tp in tops.values() if tp > cy]
        if d:
            offs.append(min(d))
    offs.sort()

    def on_row(b, up=0.8):
        if not offs:
            return True
        o = tops[b[6]] - (b[1] + b[3]) / 2.0
        return offs[0] - 0.8 * b[7] <= o <= offs[-1] + up * b[7]

    def below_row(b):
        """[v10.02] 다른 줄의 코드보다 보표에 가까이 내려온 자리(라쿠카라차: 빠르기말이 있는 첫 줄만 코드가 높다) — 글꼴 모양까지 맞아야 받는다"""
        return bool(offs) and b[5] and 1.3 * b[7] <= tops[b[6]] - (b[1] + b[3]) / 2.0 < offs[0] - 0.8 * b[7]

    def right_mate(b):
        """바로 오른쪽 0.9칸 안에 떨어져 읽힌 조각(B♭의 ♭ 등)"""
        return next((q for q in left if q is not b and q[6] == b[6] and q[5] == b[5] and 0 <= q[0] - b[2] <= 0.9 * b[7]
                     and min(q[3], b[3]) - max(q[1], b[1]) > 0.3 * (b[3] - b[1])), None)
    rest = []
    for b in left:
        x0, y0, x1, y1, n, above, line, il = b
        w, h = x1 - x0, y1 - y0
        mate = right_mate(b) if above and n == 1 else None
        if mate is None and above and n == 1:
            # 앞 단계가 ♭ 조각만 따로 읽어 둔 것(B♭을 'B'로) — 합쳐서 다시 읽는다
            c_ = next((c for c in covered if -0.1 * il <= c[0] - x1 <= 0.6 * il and c[2] - c[0] <= 0.9 * il
                       and min(c[3], y1) - max(c[1], y0) > 0.3 * h), None)
            if c_ is not None:
                mate = (int(c_[0]), y0, int(c_[2]) + 1, y1, 1)
        if mate is not None:
            rest.append((x0, min(y0, mate[1]), mate[2], max(y1, mate[3]), n + mate[4], above, line, il))
            continue
        if above and n == 1 and (on_row(b, 2.2) or below_row(b)) and 0.45 <= w / float(h) <= 1.3 and hs and 0.8 <= h / float(hs[len(hs) // 2]) <= 1.25:
            ink = gray[y0:y1, x0:x1] < 140
            sc = sorted(((max(brush._iou_centered(ink, t) for t in v), k) for k, v in tpl.items()), reverse=True)
            # [v10.0] 이 쪽에 본보기가 없는 글자와도 견준다(본보기에 G만 있으면 C를 G로 읽었다)
            other = max([v for k, v in _syn_scores(ink).items() if k not in tpl] or [0.0]) if sc and sc[0][0] >= 0.8 else 0.0
            if sc and sc[0][0] >= 0.8 and (len(sc) < 2 or sc[0][0] - sc[1][0] >= 0.08) and other < sc[0][0] - 0.02:
                chords.append({"text": sc[0][1], "kind": "text", "x0": float(x0), "x1": float(x1),
                               "y": (y0 + y1) / 2.0, "h": float(h), "src": "ocr"})
                continue
        if n >= 2 or above:
            rest.append(b)
    # [v10.02] 겹세로줄 위에 걸쳐 오선까지 내려온 코다(지금 이 순간 18마디): 띠의 아래 끝에 닿아 위에서 빠진다
    for m in score.measures:
        g = (staff_groups or {}).get(m.system) or []
        bd = getattr(m, "_src_bounds", None)
        if not g or not bd or bd[1] > 1e8 or getattr(m, "end_barline", "normal") not in ("double", "repeat_end", "final"):
            continue
        il = (g[0][4] - g[0][0]) / 4.0
        if any(abs(q["x"] - bd[1]) < 4 * il and q["line"] == m.system for q in syms):
            continue
        xa, ya = int(max(0, bd[1] - 3.2 * il)), int(max(0, g[0][0] - 5.5 * il))
        reg = (gray[ya:int(g[0][0] + 0.8 * il), xa:int(bd[1] + 3.2 * il)] < 140).astype(np.uint8)
        reg[max(0, int(round(g[0][0] - 0.1 * il)) - ya):] = 0          # 오선 첫 줄에서 자른다(코다는 그 위로 3칸 넘게 남는다)
        n_, l_, s_, _c = cv2.connectedComponentsWithStats(reg, connectivity=8)
        for j in range(1, n_):
            x_, y_, w_, h_ = (int(v) for v in s_[j][:4])
            if not (2.2 * il <= h_ <= 4.3 * il and 1.4 * il <= w_ <= 3.0 * il) or y_ == 0:
                continue
            t = max((brush._iou_centered(l_[y_:y_ + h_, x_:x_ + w_] == j, q) for q in (
                brush._template("\uE048", 4 * il * float(f)) for f in np.arange(0.6, 1.45, 0.05)) if q is not None), default=0.0)
            if t >= 0.68:
                syms.append({"kind": "coda", "x": xa + x_ + w_ / 2.0, "y": ya + y_ + h_ / 2.0, "h": float(h_), "line": m.system, "score": round(float(t), 2)})
                break
    # [v10.30] 코드 이름은 글자 모양으로 먼저 읽는다(chord_shapes) — 글자 인식 도구가 없어도 되고, 낱말 사전에 없는 'A♭7'도 읽는다.
    from . import chord_shapes as _cs
    seen_, used = [], []
    for b in left:
        if b[5]:
            r = _cs.read(gray, b[:4], b[7], 9.0)
            if r and r[1] >= 0.8 and r[2][2] >= b[2] - 0.35 * b[7]:
                seen_.append((b, r))
    if not offs:                                          # 먼저 읽힌 코드가 없는 쪽: 여럿이 한 높이에 늘어서 있으면 그것이 코드 줄이다
        o_ = sorted(tops[b[6]] - (r[2][1] + r[2][3]) / 2.0 for b, r in seen_)
        if len(o_) >= 4 and len({r[0] for _b, r in seen_}) >= 3:
            md, q_ = o_[len(o_) // 2], [b[7] for b, _r in seen_]
            offs = [v for v in o_ if abs(v - md) <= 1.6 * q_[0]]
            if len(offs) < max(4, 0.6 * len(o_)):
                offs = []
    if offs:
        done = [(c["x0"], c["y"] - c["h"] / 2.0, c["x1"], c["y"] + c["h"] / 2.0) for c in chords]
        for b, r in seen_:
            q = r[2]
            if not on_row((q[0], q[1], q[2], q[3], 1, True, b[6], b[7]), 0.8 if len(r[0]) == 1 else 2.2) or any(
                    min(q[2], d[2]) - max(q[0], d[0]) > 0.3 * (d[2] - d[0]) and min(q[3], d[3]) > max(q[1], d[1]) for d in used):
                continue
            hit = [c for c, d in zip(chords, done) if min(q[2], d[2]) - max(q[0], d[0]) > 0.3 * (d[2] - d[0]) and min(q[3], d[3]) > max(q[1], d[1])]
            if hit and any(len(c["text"]) >= len(r[0]) for c in hit):
                continue
            chords[:] = [c for c in chords if not any(c is h_ for h_ in hit)]
            done = [(c["x0"], c["y"] - c["h"] / 2.0, c["x1"], c["y"] + c["h"] / 2.0) for c in chords]
            used.append(q)
            chords.append({"text": r[0], "kind": "text", "x0": float(q[0]), "x1": float(q[2]), "y": (q[1] + q[3]) / 2.0, "h": float(q[3] - q[1]), "src": "ocr"})
            done.append(q)
        rest = [b for b in rest if not any(min(b[2], d[2]) - max(b[0], d[0]) > 0.5 * (b[2] - b[0]) and min(b[3], d[3]) - max(b[1], d[1]) > 0.5 * (b[3] - b[1]) for d in used)]
    if not tess:
        return words, chords, syms
    # 가사 줄(같은 높이에 다섯 낱말 넘게 나란한 것)은 글자 인식에 넣지 않는다
    todo = []
    W_ = gray.shape[1]
    for b in rest:
        row = sum(1 for q in rest if q[6] == b[6] and q[5] == b[5] and abs((q[1] + q[3]) - (b[1] + b[3])) <= 1.0 * b[7])
        # [v9.70] 마디 끝(겹세로줄·끝줄) 바로 아래의 낱말(얼굴 찌푸리지 말아요 'D.C.')은 가사 줄과 같은 높이여도 지시어일 수 있다
        at_end = any(q.system == b[6] and getattr(q, "end_barline", "normal") not in ("normal", "") and getattr(q, "_src_bounds", None)
                     and abs(b[2] - min(q._src_bounds[1], W_)) < 2.5 * b[7] for q in score.measures)
        if row <= 5 or at_end or (offs and b[5] and on_row(b)):      # 코드 높이의 줄은 낱말이 많아도 코드 줄이다
            todo.append(b)
    todo = todo[:max_words]
    pad = 3
    H, W = gray.shape[:2]
    crops = [gray[max(0, b[1] - pad):min(H, b[3] + pad), max(0, b[0] - pad):min(W, b[2] + pad)] for b in todo]
    for b, (t, cf) in zip(todo, _ocr_lines(crops, *tess)):
        x0, y0, x1, y1, n, above, line, il = b
        k = word_key(t)
        if k and cf >= 35:
            words.append({"key": k, "text": NAV_TEXT.get(k) or WORD_TEXT[k], "kind": "text", "x0": float(x0), "x1": float(x1),
                          "y": (y0 + y1) / 2.0, "h": float(y1 - y0), "src": "ocr"})
            continue
        q = _normalize(t.replace(" ", ""))
        vm = re.match(r"^[1-3][.,]?([A-Ga-g].*)$", t.replace(" ", "")) if above else None
        if vm and cf >= 55:
            # [v9.98] 볼타 번호와 붙어 읽힌 코드(행진 21마디 '1.C'): 번호와 점 뒤의 조각들이 코드다
            c_ = (gray[y0:y1, x0:x1] < 140).astype(np.uint8)
            nn, _lb, stt, _cc = cv2.connectedComponentsWithStats(c_, connectivity=8)
            cs = sorted((int(stt[j][0]), int(stt[j][0] + stt[j][2]), int(stt[j][1]), int(stt[j][1] + stt[j][3])) for j in range(1, nn)
                        if stt[j][4] >= 0.01 * il * il)
            q2 = _normalize(vm.group(1)[0].upper() + vm.group(1)[1:])
            if len(cs) >= 3 and cs[1][3] - cs[1][2] <= 0.6 * il and _ch.is_chord_text(q2):
                cx0, cx1 = min(c[0] for c in cs[2:]), max(c[1] for c in cs[2:])
                cy0, cy1 = min(c[2] for c in cs[2:]), max(c[3] for c in cs[2:])
                chords.append({"text": q2, "kind": "text", "x0": float(x0 + cx0), "x1": float(x0 + cx1), "y": y0 + (cy0 + cy1) / 2.0,
                               "h": float(cy1 - cy0), "src": "ocr"})
                continue
        sure = False
        if above and n == 1 and t.strip() in ("O", "o", "0", "c", "(") and offs:      # 둥근 C를 O로 읽은 것
            sy_ = _syn_scores(gray[y0:y1, x0:x1] < 140)
            if sy_.get("C", 0.0) >= 0.85 and sy_["C"] >= max(v for k, v in sy_.items() if k != "C") + 0.03:
                q, cf = "C", max(cf, 60)
        if above and len(q or "") == 1 and q in "ABCDEFG" and n == 1 and 60 <= cf < 80 and offs:      # [v10.0] 글꼴 모양이 거들 때만
            sy_ = sorted(((v, k) for k, v in _syn_scores(gray[y0:y1, x0:x1] < 140).items()), reverse=True)
            sure = bool(sy_) and sy_[0][1] == q and sy_[0][0] >= 0.7 and (len(sy_) < 2 or sy_[0][0] - sy_[1][0] >= 0.04)
        if above and q and q[0] in "ABCDEFG" and _ch.is_chord_text(q) and cf >= 60 and y1 - y0 <= 2.3 * il \
                and (len(q) > 1 or ((cf >= 80 or sure) and offs)) and (on_row(b, 2.2 if len(q) > 1 and cf >= 85 else 0.8) or (below_row(b) and (
                    _syn_ok(gray[y0:y1, x0:x1] < 140, q) if len(q) == 1 else cf >= 80))):      # 한 글자는 같은 쪽에 다른 코드가 있을 때만
            chords.append({"text": q, "kind": "text", "x0": float(x0), "x1": float(x1), "y": (y0 + y1) / 2.0,
                           "h": float(y1 - y0), "src": "ocr"})
    return words, chords, syms
