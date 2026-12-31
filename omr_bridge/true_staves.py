# omr_bridge/true_staves.py
"""[v11.20] 오선을 PDF의 선에서 정확히 알아, Audiveris가 오선을 잘못 잡은 쪽을 찾아 다시 읽게 한다.

덧줄이 빽빽하게 이어지면(여섯잇단 화음이 마디마다 되풀이되는 Wehmut) Audiveris는 덧줄을 오선으로 여겨 보표를 한두 줄 어긋나게 잡고,
그 바람에 한 줄(시스템)을 둘로 가르기도 한다. PDF에 든 선으로 참 오선을 알 수 있으므로, 어긋난 쪽은 음 밖의 덧줄을 지운 그림으로
한 번 더 읽힌다(음 자체는 뒤에 PDF의 글꼴에서 정확히 넣으므로 덧줄이 없어도 음높이는 잃지 않는다)."""
import numpy as np


def staves(vec):
    """[[다섯 줄 y]…] 위에서 아래로. 다섯 줄이 고른 간격으로 선 것만"""
    hs = (vec or {}).get("hlines") or []
    if not hs:
        return []
    width = max(l[1] for l in hs) - min(l[0] for l in hs)
    rows = []
    for l in sorted(hs, key=lambda l: l[2]):
        if l[1] - l[0] < 0.03 * width:                       # 덧줄
            continue
        if rows and l[2] - rows[-1][0] < 2.0:
            rows[-1][1] += l[1] - l[0]
        else:
            rows.append([l[2], l[1] - l[0]])
    ys = [y for y, w in rows if w > 0.35 * width]
    out, i = [], 0
    while i + 4 < len(ys):
        d = np.diff(ys[i:i + 5])
        if d.max() - d.min() < 0.12 * d.mean() + 0.8:
            out.append([float(v) for v in ys[i:i + 5]])
            i += 5
        else:
            i += 1
    return out if len(out) * 5 == len(ys) else []            # 남는 줄이 있으면 오선보가 아니거나 잘못 센 것이다


def systems(vec, st):
    """줄 머리의 세로선으로 이어진 보표끼리 한 줄: [[보표 번호…]…]"""
    out = []
    for i, ys in enumerate(st):
        il = (ys[4] - ys[0]) / 4.0
        left = min((l[0] for l in vec["hlines"] if abs(l[2] - ys[0]) < 2 and l[1] - l[0] > 4 * il), default=None)
        joined = bool(out) and left is not None and any(abs(v[0] - left) < 0.6 * il and v[1] < st[i - 1][4] + 0.3 * il and v[2] > ys[0] - 0.3 * il
                                                       and v[1] > st[i - 1][0] - 9 * il for v in vec["vlines"])
        if joined:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def wrong(groups, vec):
    """Audiveris가 잡은 보표(groups)가 참 오선과 다르면 다른 보표의 수(갈라진 줄 포함), 맞거나 모르면 0"""
    st = staves(vec)
    if not st:
        return 0
    il = (st[0][4] - st[0][0]) / 4.0
    got = [(k, ys) for k, grp in sorted((groups or {}).items()) for ys in grp]
    bad = sum(1 for ys in st if not any(abs(q[0] - ys[0]) < 0.45 * il and abs(q[4] - ys[4]) < 0.45 * il for _k, q in got))
    bad += sum(1 for _k, q in got if not any(abs(q[0] - ys[0]) < 0.45 * il for ys in st))
    for s in systems(vec, st):
        ks = {k for i in s for k, q in got if min(abs(q[0] - st[i][0]), abs(q[4] - st[i][4])) < 0.45 * il}
        bad += max(0, len(ks) - 1)
    return bad


def erase_ledgers(gray, vec, glyphs):
    """덧줄을 머리·기둥에 닿은 데만 남기고 지운 그림"""
    out = gray.copy()
    st = staves(vec)
    il = (st[0][4] - st[0][0]) / 4.0
    H, W = gray.shape[:2]
    keep = np.zeros((H, W), dtype=bool)
    for g in glyphs or []:
        if g.get("code"):
            keep[max(0, int(g["y0"]) - 1):int(g["y1"]) + 2, max(0, int(g["x0"]) - 1):int(g["x1"]) + 2] = True
    for x, y0, y1, w in vec["vlines"]:
        r = w / 2.0 + 1.0
        keep[max(0, int(y0)):int(y1) + 1, max(0, int(x - r)):int(x + r) + 1] = True
    for a, b, y, w in vec["hlines"]:
        if b - a > 5 * il or any(ys[0] - 0.3 * il < y < ys[4] + 0.3 * il for ys in st):
            continue
        r = w / 2.0 + 1.5
        s = (slice(max(0, int(y - r)), int(y + r) + 2), slice(max(0, int(a) - 1), int(b) + 2))
        part = out[s]
        part[~keep[s]] = 255
    return out
