# omr_bridge/implicit.py
"""[v10.90] 악보에 적지 않고 생략한 박자 관례를 읽는다(피아노 반주가 붙은 가곡에 흔하다).

1. settle_capacity — Audiveris가 센 길이로 한 줄의 박자를 바꿔 잡은 것을, 인쇄된 박자표에 꼭 맞는 성부가 있으면 되돌린다.
2. implicit_triplets — 숫자 3 없이 이어지는 셋잇단음표: 8분·16분음표 셋(여섯·아홉)씩 묶인 빔을 모두 셋잇단으로 보면 마디가 꼭 찰 때만."""
from itertools import combinations

from score.model import voice_key


def _nominal(score):
    """마디마다 인쇄된 박자표의 길이(4분음표 단위)"""
    return {k: 4.0 * b / t if t else score.capacity() for k, (b, t) in _times(score).items()}


def _times(score):
    b, t, out = score.beats, score.beat_type, {}
    for m in score.measures:
        if m.time_sig_change:
            b, t = m.time_sig_change[:2]
        out[id(m)] = (b, t)
    return out


def _voices(m):
    """{(보표, 성부): [자리마다 음 하나(화음은 대표)]} — 왼쪽부터"""
    out, seen = {}, set()
    for e in sorted((e for e in m.elements if not e.is_grace), key=lambda e: e.src_x):
        if e.chord_group != -1:
            if e.chord_group in seen:
                continue
            seen.add(e.chord_group)
        out.setdefault(voice_key(e), []).append(e)
    return out


def settle_capacity(score):
    """인쇄된 박자표와 다른 길이로 잡힌 줄(Audiveris가 표시 없는 셋잇단을 그대로 세어 4/4를 4.5박으로 봄 — Erstarrung 전체).
    그 줄에서 인쇄된 박자에 꼭 맞는 성부가 있는 마디가 절반을 넘고, 바꿔 잡은 길이에 맞는 마디보다 적지 않으면 인쇄된 박자를 따른다."""
    nom, by, out = _nominal(score), {}, []
    for m in score.measures:
        c = m.target_capacity
        if c is not None and abs(c - nom[id(m)]) > 0.01:
            by.setdefault((m.system, c, nom[id(m)]), []).append(m)
    for (_s, c, n), ms in by.items():
        fit = {n: 0, c: 0}
        for m in ms:
            for q in (n, c):
                v = m.quarter_sum_by_voice(q)
                fit[q] += any(abs(x - q) < 0.01 and len(es) >= 2 for k, x in v.items() for es in [[e for e in m.elements if voice_key(e) == k]])
        if fit[n] >= max(1, 0.5 * len(ms)) and fit[n] >= fit[c]:
            for m in ms:
                m.target_capacity = n
                out.append(m.number)
    return out


def _runs(es):
    """이어진 음들에서 셋잇단 후보(같은 길이 3·6·9·12개, 한 빔)들"""
    out, i = [], 0
    while i < len(es):
        j = i
        while j < len(es) and es[j].beam_group == es[i].beam_group and es[i].beam_group not in (-1, None):
            j += 1
        g = es[i:j]
        if len(g) in (3, 6, 9, 12) and all(e.kind == "note" and not e.in_triplet and not e.dotted for e in g) \
                and len({e.duration_base for e in g}) == 1 and g[0].duration_base in (8, 16):
            out.append(g)
        i = max(j, i + 1)
    return out


def _join(m, sn, vs):
    """한 보표에서 차례로 이어지는(서로 겹치지 않는) 성부들을 한 줄로. 겹치면 None"""
    q = sorted(vs, key=lambda k: vs[k][0].src_x)
    if any(vs[a][-1].src_x >= vs[b][0].src_x for a, b in zip(q, q[1:])):
        return None
    return q, [e for k in q for e in vs[k]]


def implicit_triplets(score):
    """반환: 고친 마디들. 원본에 숫자가 없으므로 화면에도 숫자를 그리지 않는다(숫자가 찍혀 있으면 뒤 단계가 찾아 보인다)."""
    out, sig = [], _times(score)
    for m in score.measures:
        cap = m.target_capacity or score.capacity()
        b, t = sig[id(m)]
        if m.free_meter or (t in (8, 16) and b % 3 == 0):
            continue                                         # 3/8·6/8·9/8·12/8은 셋씩 묶는 것이 본래 박자다
        V = _voices(m)
        size = lambda es: sum(cap if e.kind == "rest" and e.duration_base == 1 and not e.dotted else e.quarter_length() for e in es)
        staffs = {k[0] for k in V}
        full = {s for s in staffs if any(k[0] == s and abs(size(es) - cap) < 0.01 for k, es in V.items())}
        ink = getattr(m, "unexplained_heads", None) or {}
        for s in staffs - full:
            if ink.get(s):
                continue                                     # 못 읽은 머리가 있으면 셈이 모자란 것이다 — 마디를 다시 읽는 쪽에 맡긴다
            vs = {k: es for k, es in V.items() if k[0] == s}
            jobs = [([k], es) for k, es in vs.items()]
            if len(vs) > 1:
                j = _join(m, s, vs)
                if j:
                    jobs.insert(0, j)
            for keys, es in jobs:
                over = size(es) - cap
                R = _runs(es)
                if over < 0.1 or not R:
                    continue
                save = [size(g) / 3.0 for g in R]
                pick = R if abs(sum(save) - over) < 0.01 else None
                if pick is None and len(R) <= 8:             # 일부만 셋잇단: 맞는 조합이 하나뿐이고, 남는 묶음이 보통 8분음표 여섯(3박)일 때만
                    ok = [c for n in range(1, len(R)) for c in combinations(range(len(R)), n) if abs(sum(save[i] for i in c) - over) < 0.01
                          and all(len(R[i]) in (6, 12) for i in range(len(R)) if i not in c)]
                    pick = [R[i] for i in ok[0]] if len(ok) == 1 else None
                if not pick:
                    continue
                if not (full - {s}) and pick is not R:
                    continue                                 # 다른 보표가 마디 길이를 확인해 주지 못하면 '모두'일 때만
                ids = {id(e) for g in pick for e in g}
                cg = {e.chord_group for g in pick for e in g} - {-1}
                v0 = keys[0][1]
                for e in m.elements:
                    if voice_key(e)[0] != s:
                        continue
                    if len(keys) > 1:
                        if getattr(e, "home", None):
                            e.home = (s, v0)
                        else:
                            e.voice_no = v0
                    if id(e) in ids or e.chord_group in cg:
                        e.in_triplet, e.tup_actual, e.tup_normal = True, 3, 2
                for g in pick:
                    for i in range(0, len(g), 3):
                        g[i].tup_hide = True
                out.append(m.number)
                break
    return sorted(set(out))
