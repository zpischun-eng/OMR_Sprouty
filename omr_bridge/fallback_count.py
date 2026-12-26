# omr_bridge/fallback_count.py
"""[v10.04] 기본 자리로 그린 기호 세기 — 원본에서 자리를 재지 못해 악보 관례대로 놓은 기호가 몇 개인지.
차이 덩어리(겹쳐 보기)는 '이미 어긋난 것'을 보여 주지만, 이것은 '아직 티가 안 나도 새 악보에서 어긋날 수 있는 것'을 보여 준다.
안에서는 언어와 무관한 키만 쓰고, 화면에 보일 때만 LABELS로 바꾼다."""

ORDER = ["head", "stem", "beam", "dot", "accidental", "rest", "arc", "tuplet", "artic", "fermata", "dynamic", "hairpin", "chord", "clef", "key", "time"]
LABELS = {"head": "음표 머리", "stem": "기둥", "beam": "빔", "dot": "점", "accidental": "임시표", "rest": "쉼표", "arc": "이음줄·붙임줄", "tuplet": "잇단 숫자",
          "artic": "아티큘레이션", "fermata": "늘임표", "dynamic": "셈여림", "hairpin": "쐐기(< >)", "chord": "코드 이름", "clef": "음자리표", "key": "조표", "time": "박자표"}


def scan(score):
    """반환: (기본 자리 목록 [{kind, measure}], 종류별 전체 개수 {kind: n})."""
    from score.model import tuplet_groups
    out, total = [], {k: 0 for k in ORDER}
    where = {}

    def put(kind, no, measured):
        total[kind] += 1
        if not measured:
            out.append({"kind": kind, "measure": no})
    for m in score.measures:
        done_c, done_f = set(), set()
        for e in m.elements:
            where[id(e)] = m.number
            if getattr(e, "drawn_as_bar", False):
                continue
            box = bool(e.src_bbox)
            if e.kind == "rest":
                put("rest", m.number, box)
            elif e.kind == "note":
                put("head", m.number, box)
                if getattr(e, "accidental", None):
                    put("accidental", m.number, getattr(e, "acc_dx", None) is not None)
                cg = e.chord_group if e.chord_group not in (-1, None) else ("e", id(e))
                if e.duration_base >= 2 and (cg, e.staff_no) not in done_c and e.head != "stemless":
                    done_c.add((cg, e.staff_no))
                    mates = [q for q in m.elements if q is e or (e.chord_group not in (-1, None) and q.chord_group == e.chord_group and q.staff_no == e.staff_no)]
                    stem = any(getattr(q, "src_stem", None) for q in mates)
                    if not getattr(e, "no_stem", False):
                        put("stem", m.number, stem)
                    if e.beam_group not in (-1, None):
                        put("beam", m.number, stem or any(getattr(q, "src_beams", None) for q in mates) or bool(getattr(e, "grace_beam", None)))
            if e.dotted:
                put("dot", m.number, getattr(e, "dot_dx", None) is not None or (e.kind == "rest" and box))
            if e.fermata:
                mates = [q for q in m.elements if q is e or (e.chord_group not in (-1, None) and q.chord_group == e.chord_group)]
                k = ("f", id(mates[0]))
                if k not in done_f:
                    done_f.add(k)
                    put("fermata", m.number, any(getattr(q, "ferm_src", None) for q in mates))
            for a in e.articulations or []:
                put("artic", m.number, a.get("dx") is not None or bool(a.get("poly")))
            d = e.dynamic or None
            if d:
                put("dynamic", m.number, d.get("x") is not None and d.get("y") is not None)
            for h in (getattr(e, "harmony", None), getattr(e, "harmony2", None)):
                if h:
                    put("chord", m.number, h.get("x") is not None and h.get("y") is not None and (h.get("src") != "ai" or bool(h.get("measured"))))      # AI가 준 자리는 어림이다
        for g, _complete in tuplet_groups(m.elements):
            e0 = g[0]
            if not getattr(e0, "tup_hide", False):
                put("tuplet", m.number, getattr(e0, "tup_src", None) is not None)
    for a in score.arcs:
        if a.start is None or a.stop is None or id(a.start) not in where:
            continue
        put("arc", where[id(a.start)], bool(getattr(a, "src_curve", None) or getattr(a, "src_curve_a", None) or getattr(a, "src_poly", None)))
    for h in getattr(score, "hairpins", None) or []:
        put("hairpin", where.get(id(h.start)), h.x1 is not None and h.y is not None)
    first = {}
    for m in sorted(score.measures, key=lambda q: q.number):
        first.setdefault(m.system, m)
    hx = getattr(score, "header_x", None) or {}
    for i, (sid, m) in enumerate(first.items()):
        for sn in sorted({e.staff_no for e in m.elements}) or [1]:
            d = (hx.get(sid) or {}).get(sn) or {}
            if not d.get("noclef"):
                put("clef", m.number, d.get("clef") is not None)
            if score.key_at(m.number):
                put("key", m.number, d.get("key") is not None)
            if i == 0 and score.time_sig_known and score.ts_symbol != "none":
                put("time", m.number, d.get("time") is not None)
    return out, total


def summarize(items):
    """여러 곡의 결과를 모은다: {kind: {n, total, songs}} — 기본 자리가 많은 종류부터."""
    r = {}
    for it in items:
        fb = it.get("fallback")
        if not fb:
            continue
        cnt = {}
        for q in fb["list"]:
            cnt[q["kind"]] = cnt.get(q["kind"], 0) + 1
        for k, t in fb["total"].items():
            s = r.setdefault(k, {"n": 0, "total": 0, "songs": 0})
            s["n"] += cnt.get(k, 0)
            s["total"] += t
            s["songs"] += 1 if cnt.get(k) else 0
    return dict(sorted(r.items(), key=lambda kv: -kv[1]["n"]))
