# omr_bridge/page_builder.py
# ---------------------------------------------------------------------------
# [v2.00] 한 페이지 인식 결과(DocumentResult) → 편집 모델 한 페이지.
#
# 예전에는 편집기(_apply_loaded)·검증 도구(compare_render)에 같은 순서의 코드가 따로 있었다.
# 여러 페이지를 다루려면 페이지마다 똑같이 처리해야 하므로 화면과 무관한 이 모듈로 모았다.
#   Score 만들기 → 유령 쉼표 정리 → 붙임줄 오인 쉼표 → 미인식 잉크(제안 음표) → 이음줄 되살리기
#   → 자동 보완 → 원본 기둥 방향 → 앞꾸밈음 → 가사 붙이기
# ---------------------------------------------------------------------------
from dataclasses import dataclass, field

from score import model as score_model
from score import editing as ed


@dataclass
class PageModel:
    score: object
    notes: list = field(default_factory=list)          # 불러오기 안내('정보')
    header_items: list = field(default_factory=list)
    title_credits: dict = field(default_factory=dict)
    barlines: dict = field(default_factory=dict)
    barline_types: dict = field(default_factory=dict)
    by_sys: list = field(default_factory=list)         # 줄별 오선 5줄(첫 보표)
    staff_groups: dict = field(default_factory=dict)
    staff_left: dict = field(default_factory=dict)
    staff_clefs: dict = field(default_factory=dict)
    staff_parts: dict = field(default_factory=dict)
    sx: float = 1.0
    sy: float = 1.0
    warnings: list = field(default_factory=list)


def _ink_tempo_marks(img, ctx, il):
    """[v6.83] tempo_marks.find를 이 페이지에 돌려, 이미 있는 빠르기 글자(PDF 글자 층·AI)와 겹치지 않는 것만 돌려준다."""
    from omr_bridge import tempo_marks, ink_check as _ik
    groups = ctx.get("staff_groups") or {}
    if not groups:
        return []
    up = ctx.get("_upscale_factor") or 1.0
    gray = _ik._gray(img, 1.0)
    tops = [grp[0][0] / up for _l, grp in sorted(groups.items()) if grp]
    il0 = il / up
    have = [it for it in (ctx.get("header_items") or []) + (ctx.get("text_items") or [])
            if "=" in (it.get("text") or "") or it.get("kind") == "tempo"]
    out = []
    bare = [it for it in have if (it.get("text") or "").strip().startswith("=")]        # [v10.30] '= 70'만 글자이고 음표는 그림인 것(다행이다)
    have = [it for it in have if not any(it is q for q in bare)]
    for t in tempo_marks.find(gray, tops, il0):
        if any(abs(h.get("y", 0) - t["y"]) < 2.5 * il0 and h.get("x0", 0) - 3 * il0 <= t["x1"]
               and t["x0"] <= h.get("x1", 0) + 3 * il0 for h in have):
            continue
        dup = [h for h in bare if abs(h.get("y", 0) - t["y"]) < 1.5 * il0 and h.get("x0", 0) - 3 * il0 <= t["x1"] and t["x0"] <= h.get("x1", 0) + 3 * il0]
        for k in ("header_items", "text_items"):
            if dup and ctx.get(k):
                ctx[k] = [h for h in ctx[k] if not any(h is q for q in dup)]
        out.append(t)
    return out


def build_page(doc, sheet: int = 1, carry_time=None) -> PageModel:
    """DocumentResult 하나(한 페이지)를 편집 모델로 만든다.
    carry_time: [v4.20] 여러 페이지 악보에서 앞 페이지 끝의 박자 (beats, beat_type) — 이 페이지 머리에 박자표가
    없을 때 그 박자를 잇는다(book.carry_time(state))."""
    img = doc.stacked_bgr
    ctx = doc.ctx
    notes = list(ctx.get("_bridge_notes") or [])          # [v6.30] 문서 읽기 단계의 알림(가상 마디줄 다시 읽기 등)
    try:                                               # [v10.41] 글자 정보에서 온 것은 원본 그림에 찍혀 있는지부터
        from omr_bridge import evidence as _evd, ink_check as _ikv0
        notes += _evd.run(ctx, _ikv0._gray(img, ctx.get("_upscale_factor") or 1.0))
    except Exception:
        import traceback
        traceback.print_exc()
    barlines = ctx.get("barlines") or {}
    barline_types = ctx.get("barline_types") or {}
    if not ctx.get("_stem_bars_done"):                  # [v10.05] 화음 기둥을 마디선으로 읽은 것
        ctx["_stem_bars_done"] = True
        try:
            from omr_bridge import rebuild as _rbd, ink_check as _iks
            _cut = _rbd.drop_stem_bars(_iks._gray(img, ctx.get("_upscale_factor") or 1.0), ctx)
            if _cut:
                notes.append(f"화음의 기둥을 마디선으로 읽은 {sum(len(v) for v in _cut.values())}곳을 지웠습니다")
        except Exception:
            import traceback
            traceback.print_exc()
    score = score_model.build_from_context(ctx, barlines, barline_types)
    try:                                               # [v9.40] Audiveris가 놓친 마디선 — 넣고 다시 조립한다
        from omr_bridge import ink_check as _ikm
        _miss_bl = [] if ctx.get("_missed_barlines_done") else _ikm.find_missed_barlines(
            score, _ikm._gray(img, ctx.get("_upscale_factor") or 1.0), ctx.get("staff_groups") or {})
        if _miss_bl:
            ctx["_missed_barlines_done"] = True
            _ikm.insert_missed_barlines(ctx, barlines, _miss_bl)
            ctx["barlines"] = barlines
            from omr_bridge import rebuild as _rbd2
            _rbd2.drop_stem_bars(_ikm._gray(img, ctx.get("_upscale_factor") or 1.0), ctx)      # [v10.05] 새로 넣은 것이 화음 기둥이면 뺀다
            score = score_model.build_from_context(ctx, barlines, barline_types)
            notes.append("Audiveris가 놓친 마디선을 원본에서 찾아 넣었습니다: "
                         + ", ".join(f"{n_}마디 안" for n_, _l, _x in _miss_bl))
    except Exception:
        import traceback
        traceback.print_exc()
    try:                                               # [v10.30] 줄 끝 예고 박자표를 마디로 셌다(사랑하면 할수록 3쪽)
        _tl = drop_tail_measures(score, ctx)
        if _tl:
            notes.append("줄 끝 예고 박자표를 마디로 센 것을 바로잡았습니다: " + ", ".join(f"{q_}마디" for q_ in _tl))
    except Exception:
        import traceback
        traceback.print_exc()
    score._omr_sheet = sheet
    score.header_x = dict(ctx.get("header_x") or {})     # [v2.30] 줄 머리 기호 원본 x
    score._glyphs, score._vectors = ctx.get("glyphs") or None, ctx.get("vectors") or None      # [v11.0]
    il = ctx["staves"][1] - ctx["staves"][0] if len(ctx.get("staves") or []) > 1 else 20.0
    rec_ = ctx.get("recognition") or {}
    # [v6.83] 그림으로만 찍힌 메트로놈 표시(♩ = 80)를 잉크에서 찾아 빠르기 글자로 더한다(PDF 글자 층·AI에 없는 것)
    try:
        _found_tm = _ink_tempo_marks(img, ctx, il)
        if _found_tm:
            ctx["header_items"] = list(ctx.get("header_items") or []) + _found_tm
            notes.append("그림으로 찍힌 빠르기 표시를 읽었습니다: " + ", ".join(t["text"] for t in _found_tm[:6]))
    except Exception:
        pass
    # [v4.20] 이어지는 페이지: 머리에 박자표가 없고 k마디에서 처음 나온다. 예전엔 그 값을 페이지 머리 박자로 삼아
    # 책을 이을 때 페이지 첫 마디에 없는 박자 바뀜이 들어갔다(천 개의 바람이 되어 3쪽: 7마디가 통째로 '넘침',
    # 노래로 배우는 음악사 15마디) — 그리고 이 페이지 안의 검사·보완도 틀린 박자로 했다.
    # 앞 페이지 끝의 박자(carry_time)를 이 페이지 머리 박자로 쓰고, k마디에는 그 박자표를 '바뀜'으로 적는다.
    # (마디 길이로 짐작하는 방법은 '교회' 끝 페이지에서 틀렸다 — 박자표 없는 2/4 구간이 앞에 있어서.)
    _k = rec_.get("time_header_missing")
    if _k and carry_time and carry_time[0] and carry_time[1]:
        _mk = next((m for m in score.measures if m.number == _k), None)
        _tv = rec_.get("time_first_value")
        if _mk is not None and _tv:
            score.beats, score.beat_type = int(carry_time[0]), int(carry_time[1])
            if not _mk.time_sig_change and tuple(_tv) != (score.beats, score.beat_type):
                _mk.time_sig_change = tuple(_tv)
            score.ts_header_inferred = True
    # [v4.50] 도돌이표가 하나도 없는 곡의 '1번 괄호'는 괄호가 아니다(이어도 사나: 장단 상자를 ENDING으로 읽음)
    if any(m_.ending for m_ in score.measures) and not any(
            m_.end_barline == "repeat_end" or getattr(m_, "start_repeat", False) for m_ in score.measures) and not (
            # [v9.98] 뒷장 맨 앞에서 시작하는 괄호는 앞장 도돌이의 2번 괄호다(옛 이야기 2쪽: '2.'가 통째로 빠짐)
            sheet > 1 and min(score.measures, key=lambda m_: m_.number).ending):
        for m_ in score.measures:
            m_.ending = None
        notes.append("도돌이표가 없는 곡이라, 괄호(1번·2번)로 읽힌 것은 지웠습니다(장단 상자 등)")
    # [v7.42] 도돌이 시작(|:) 마디에서 바로 시작하는 '1번 괄호'는 괄호가 아니다 — 1번 괄호는 되풀이
    # 구간의 끝에 붙는다(쾌지나칭칭나네: 장구 장단 상자 윗변을 ENDING으로 읽어 3·4마디에 '1.'이 붙었다).
    _ms = sorted(score.measures, key=lambda m_: m_.number)
    _i = 0
    while _i < len(_ms):
        if _ms[_i].ending and (_i == 0 or _ms[_i - 1].ending != _ms[_i].ending):
            _j = _i
            while _j + 1 < len(_ms) and _ms[_j + 1].ending == _ms[_i].ending:
                _j += 1
            if getattr(_ms[_i], "start_repeat", False) and not any(
                    m_.ending and m_.ending != _ms[_i].ending for m_ in _ms):
                for _k in range(_i, _j + 1):
                    _ms[_k].ending = None
                notes.append(f"도돌이 시작 마디에서 시작하는 괄호({_ms[_i].number}마디)는 괄호가 아니라 지웠습니다")
            _i = _j + 1
            continue
        _i += 1
    try:                                               # [v4.50] 줄 머리 대괄호
        from omr_bridge import ink_check as _ikb
        score.bracket_systems = _ikb.detect_brackets(_ikb._gray(img, ctx.get("_upscale_factor") or 1.0),
                                                     ctx.get("staff_groups") or {}, ctx.get("staff_left") or {})
        _ikb.detect_part_brackets(score, _ikb._gray(img, ctx.get("_upscale_factor") or 1.0), ctx.get("staff_groups") or {},
                                  ctx.get("staff_left") or {})                    # [v10.02]
        from omr_bridge import rebuild as _rbb
        _rbb.bracket_tips(score, _ikb._gray(img, ctx.get("_upscale_factor") or 1.0), ctx.get("staff_groups") or {}, ctx.get("staff_left") or {})   # [v10.05]
    except Exception:
        score.bracket_systems = set()
    try:                                               # [v4.50] X 머리 자리의 음표에 표시(인식 때는 검은 머리로 칠해 넣었다)
        from omr_bridge import xheads as _xh, ink_check as _ikx
        _nxh = _xh.mark_score(score, _ikx._gray(img, ctx.get("_upscale_factor") or 1.0))
        if _nxh:
            notes.append(f"X표 머리 음표 {_nxh}개를 찾았습니다(말붙임·손뼉)")
    except Exception:
        pass
    try:                                               # [v6.83] 마름모 머리 자리의 음표에 표시
        from omr_bridge import dheads as _dh, ink_check as _ikd
        _ndh = _dh.mark_score(score, _ikd._gray(img, ctx.get("_upscale_factor") or 1.0))
        if _ndh:
            notes.append(f"마름모 머리 음표 {_ndh}개를 찾았습니다")
    except Exception:
        pass
    pdf_ts = apply_pdf_time_signatures(score, ctx.get("pdf_time_sigs") or [], ctx.get("staff_groups") or {},
                                       barlines, il)
    if pdf_ts:
        notes.append("PDF 글자 층의 박자표를 그대로 썼습니다: " + ", ".join(pdf_ts[:8]) + (" …" if len(pdf_ts) > 8 else ""))
    # [v7.14] Audiveris가 국악식 박자표의 숫자 '10'을 ₵·C 기호로 읽은 경우도 본다(천재교육 강원도 아리랑: 10/8을 2/2로)
    _sym_ts = (getattr(score, "ts_symbol", None) in ("cut", "common")) and not pdf_ts
    _gin = []
    try:
        from omr_bridge import finetune as _ftr
        _ftr.drop_text_rests(score, ctx.get("staff_groups") or {})      # [v10.02]
        from omr_bridge import ink_check as _ikr
        _ftr.drop_pale_heads(score, _ikr._gray(img, ctx.get("_upscale_factor") or 1.0))
    except Exception:
        pass
    if not pdf_ts:                                     # [v10.02] 곡 가운데에서 바뀌는 국악식 박자표(수심가·엮음수심가)
        try:
            from omr_bridge import ink_check as _ik, gugak_ts as _gt
            _gin = _gt.apply(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0), ctx.get("staff_groups") or {})
        except Exception:
            _gin = []
        if _gin:
            _sym_ts = False
            notes.append("국악식 박자표(숫자 위에 음표)가 곡 가운데에서 바뀝니다: " + ", ".join(f"{n_}마디 {v_}박" for n_, v_, _b, _d in _gin))
    if not _gin and (not getattr(score, "time_sig_known", True) or _sym_ts):
        # [v4.50] 국악식 박자표(숫자 위·음표 아래) — Audiveris는 아래 음표를 1마디 첫 음으로 읽는다
        try:
            from omr_bridge import ink_check as _ik
            _gk = _ik.detect_gugak_time(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0),
                                        ctx.get("staff_groups") or {}, force=_sym_ts)
            if not _gk and _sym_ts:
                _gk = _ik.detect_gugak_time_in_symbol(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0),
                                                      ctx.get("staff_groups") or {})
            if not _gk and not _sym_ts:
                # [v9.98] 아래 음표까지 통째로 놓친 국악식 박자표(편수대엽 16박): 모든 마디의 길이가 그 값과 꼭 맞을 때만
                _g2 = _ik.detect_gugak_time_in_symbol(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0), ctx.get("staff_groups") or {})
                if _g2:
                    _len = _g2[0] * 4.0 / _g2[1] * (1.5 if _g2[2] else 1.0)
                    if all(abs(sum(e_.quarter_length() for e_ in m_.elements if not e_.is_grace) - _len) < 1e-6 for m_ in score.measures):
                        _gk = _g2
            if _gk and _sym_ts:
                score.ts_symbol = None
            if _gk:
                _b, _bt = _ik.apply_gugak_time(score, _gk)
                notes.append(f"국악식 박자표(숫자 {_gk[0]} 위에 음표)를 찾았습니다 — {_b}/{_bt}로 검사합니다"
                             f"(1마디 맨 앞에 음표로 잘못 읽힌 것은 지웠습니다)")
        except Exception:
            pass
    if not getattr(score, "time_sig_known", True):
        # [v3.80] Audiveris가 박자표를 못 읽었으면 원본 그림에서 직접 찾아본다
        try:
            from omr_bridge import ink_check as _ik
            det = _ik.detect_time_signature(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0),
                                            ctx.get("staff_groups") or {})
        except Exception:
            det = None
        if det:
            score.beats, score.beat_type, score.ts_symbol, score.time_sig_known = det[0], det[1], det[2], True
            first_ = min(score.measures, key=lambda m: m.number)
            first_.ts_printed = det
            notes.append(f"인식되지 않은 박자표를 원본 그림에서 찾았습니다: {det[0]}/{det[1]}")
    # [v7.92] 이어지는 페이지에 박자표가 하나도 없으면 앞 페이지 끝 박자를 잇는다(통일비빔밥 2쪽 — 12/8 구간)
    if not getattr(score, "time_sig_known", True) and carry_time and carry_time[0] and carry_time[1] \
            and not (rec_.get("time_printed") or {}):
        score.beats, score.beat_type, score.time_sig_known = int(carry_time[0]), int(carry_time[1]), True
        score.ts_header_inferred = True
    if score._vectors:
        _page_meter(score, carry_time)
        _exact(score, ctx.get("staff_groups") or {}, carry=carry_time)
    # [v7.92] 줄 머리마다 찍힌 박자표를 원본에서 읽어, Audiveris가 놓친 곡 머리·곡 가운데 박자표(12/8 등)를 넣는다
    try:
        from omr_bridge import ink_check as _ik
        try:
            from omr_bridge import finetune as _ft0
            _ft0.close_lines(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0), ctx.get("staff_groups") or {}, ctx.get("barlines"))
            _ik.reconcile_barlines(score, ctx.get("barlines"))            # [v9.20] '12'의 '1'을 읽은 가짜 마디선
        except Exception:
            pass
        _dets = _ik.detect_system_time_signatures(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0),
                                                  ctx.get("staff_groups") or {})
        try:
            _mids = _ik.detect_midline_time_signatures(score, _ik._gray(img, ctx.get("_upscale_factor") or 1.0),
                                                       ctx.get("staff_groups") or {})
        except Exception:
            _mids = {}
        _tsd = _ik.apply_system_time_signatures(score, _dets, rec_.get("time_printed") or {}, _mids)
        if _tsd:
            score.time_sig_known = True
            notes.append("Audiveris가 놓친 박자표를 원본(줄 머리·마디 앞)에서 읽어 넣었습니다: " + ", ".join(_tsd))
    except Exception:
        pass
    try:                                                   # [v9.41] 음자리표가 찍히지 않은 악보(성가 292번)와 그 조표
        from omr_bridge import ink_check as _ik
        _gq = _ik._gray(img, ctx.get("_upscale_factor") or 1.0)
        _ik.drop_tall_rests(score, ctx.get("staff_groups") or {})                        # [v9.50]
        notes += _ik.demote_key_to_accidental(score, ctx.get("staff_groups") or {})      # [v9.42]
        notes += _ik.shift_key_change_to_line_head(score, _gq, ctx.get("staff_groups") or {})    # [v9.44]
        notes += _ik.drop_backfilled_key(score, _gq, ctx.get("staff_groups") or {})      # [v9.43]
        if _ik.mark_absent_clefs(score, _gq, ctx.get("staff_groups") or {}):
            notes += _ik.recover_header_key(score, _gq, ctx.get("staff_groups") or {})
    except Exception:
        import traceback
        traceback.print_exc()
    if not getattr(score, "time_sig_known", True):
        imp = ed.infer_implied_meter(score)            # [v3.63] 박자표 없음: 숨은 박자 또는 자유 리듬
        notes.append(f"원본에 박자표가 없습니다 — 마디 길이가 대부분 {imp:g}박이라 그 길이로 검사합니다" if imp else
                     "원본에 박자표가 없습니다 — 마디마다 길이가 달라 자유 리듬(그레고리오 성가 등)으로 보고 "
                     "박자 검사를 하지 않습니다")
    else:
        try:                                               # [v10.90] 인쇄된 박자에 맞는 성부가 있으면 바꿔 잡은 길이를 되돌린다
            from omr_bridge import implicit as _imp0
            _imp0.settle_capacity(score)
        except Exception:
            import traceback
            traceback.print_exc()
    # [v3.90] 박자 있는 곡 안의 낭송 줄: 한 줄이 통째로 한 마디이고 온음표(낭송음)가 있으며 길이가 박자와 다르면
    # 그 마디만 자유 리듬(시편 응송 — 후렴은 6/8, 절은 낭송. 성가 492번 8~11마디)
    if getattr(score, "time_sig_known", True):
        per_line = {}
        for m_ in score.measures:
            per_line.setdefault(m_.system, []).append(m_)
        n_free = 0
        for ln_, ms_ in per_line.items():
            if len(ms_) != 1:
                continue
            m_ = ms_[0]
            if any(e.kind == "note" and e.duration_base == 1 for e in m_.elements) and \
                    abs(ed.free_capacity(m_) - ed._capacity_of(score, m_)) > 0.01:
                m_.free_meter = True
                n_free += 1
        if n_free:
            notes.append(f"낭송 줄(온음표 하나에 가사 여러 낱말) {n_free}마디는 박자 검사를 하지 않습니다")
    if not pdf_ts:
        _hm = ed.fix_header_meter(score)               # [v4.20] 머리 박자표를 반·두 배로 읽은 경우
        if _hm:
            notes.append(f"곡 머리 박자표를 마디 길이에 맞춰 {_hm[0]}/{_hm[1]}로 바로잡았습니다(대부분의 마디가 그 길이)")
    ts_added = [] if pdf_ts else ed.infer_missed_time_changes(score, rec_.get("time_printed") or {})
    # [v3.40] 원본에 찍힌 박자표를 마디에 기억 — 줄 첫머리에 다시 찍힌 박자표(값이 같아도)를 원본처럼 그리고,
    # C·₵ 기호면 숫자 대신 기호로
    syms_ = rec_.get("time_symbols") or {}
    for m_ in score.measures:
        pv = (rec_.get("time_printed") or {}).get(m_.number)
        if pv is not None and not (pdf_ts and getattr(m_, "ts_printed", None)):
            m_.ts_printed = (pv[0], pv[1], syms_.get(m_.number))
    # [v9.50] Audiveris가 줄 가운데 박자표를 잘못 읽은 것(첫사랑 25마디: 9/8 → 3/8, PC에 따라 다르게 읽힌다) —
    # 원본 모양으로 읽은 값이 다르고, 읽힌 음이 Audiveris 값은 넘치고 원본 값 안에는 들 때만 바꾼다
    try:
        for m_ in score.measures:
            d_ = (_mids or {}).get(m_.number)
            if not d_ or not m_.time_sig_change or tuple(m_.time_sig_change[:2]) == (int(d_[0]), int(d_[1])):
                continue
            new_, old_ = 4.0 * d_[0] / d_[1], 4.0 * m_.time_sig_change[0] / m_.time_sig_change[1]
            tot_ = max(m_.quarter_sum_by_voice(new_).values() or [0.0])
            if old_ + 1e-6 < tot_ <= new_ + 1e-6 or (abs(tot_ - new_) < 1e-6 and abs(tot_ - old_) > 1e-6):
                m_.time_sig_change = (int(d_[0]), int(d_[1]))
                m_.ts_printed = (int(d_[0]), int(d_[1]), d_[2])
                m_.target_capacity = None
                if d_[3] is not None:
                    m_.ts_src_x = float(d_[3])
                notes.append(f"{m_.number}마디 박자표를 원본대로 {d_[0]}/{d_[1]}로 바로잡았습니다")
    except NameError:
        pass
    # [v9.41] 줄 가운데 찍힌 박자표가 '값이 같다'고 본 뒤에 앞쪽 박자 바뀜(3/4)이 들어오면 흐름이 어긋난다
    # (성가 035번: 12마디 3/4 → 14마디 C). 원본에서 읽은 마디만 다시 견줘 바뀜으로 넣는다.
    try:
        _run = (score.beats, score.beat_type)
        for m_ in sorted(score.measures, key=lambda q: q.number):
            if m_.time_sig_change:
                _run = tuple(m_.time_sig_change)
            elif m_.number in (_mids or {}) and getattr(m_, "ts_printed", None) \
                    and tuple(m_.ts_printed[:2]) != tuple(_run):
                m_.time_sig_change = _run = tuple(m_.ts_printed[:2])
                m_.target_capacity = None
    except NameError:
        pass
    if ts_added:
        notes.append("인식되지 않은 박자표를 마디 길이로 찾아 넣었습니다: " +
                     ", ".join(f"{n}마디 {b}/{bt}" for n, (b, bt) in ts_added))
    n_ghost = ed.remove_ghost_rests(score, il, ctx.get("staff_groups"))
    if n_ghost:
        notes.append(f"Audiveris가 잘못 만든 유령 쉼표 {n_ghost}개를 자동으로 지웠습니다")
    n_tie = ed.fix_tie_rests(score, il)
    if n_tie:
        notes.append(f"붙임줄을 쉼표로 잘못 읽은 곳 {n_tie}군데를 붙임줄로 바로잡았습니다")
    score.suggestions, score.ink_blobs = [], []
    try:
        from omr_bridge import ink_check as ik
        up = ctx.get("_upscale_factor", 1.0)
        omr = ctx.get("_omr_path")
        groups = ctx.get("staff_groups")
        n_ph = ik.drop_phantom_heads(score, omr, img, up)
        if n_ph:
            notes.append(f"빔·이음줄 자리를 음표로 잘못 읽은 '유령 음표' {n_ph}개를 지웠습니다")
        # [v4.11] drop_notes_in_text(글자 상자 안의 Audiveris 음표 지우기)는 쓰지 않는다 — v4.00 전곡 검증에서
        # 교과서 2곡의 진짜 음표가 사라진 것으로 보인다. 글자를 음표로 넣는 문제는 아래 '머리 후보 제외'로 막는다.
        ik.assign_stem_dirs(score, img, groups, up)          # 제안 음표의 성부 판단에도 쓴다(먼저)
        n_fa = ik.drop_flag_arcs(score, groups)          # [v4.50] 꼬리를 이음줄로 읽은 것
        if n_fa:
            notes.append(f"8분음표 꼬리를 이음줄로 잘못 읽은 {n_fa}곳을 지웠습니다")
        blobs = ik.find_unrecognized(img, omr, groups, score, up)
        # [v4.80] 작은 머리가 여럿 남았으면(보통 크기와 작은 크기 음표가 섞인 악보 — 2부 합창의 작은 윗성부)
        # 작은 머리 스위치를 켠 보조 인식을 한 번 더 돌려 머리 위치를 보탠다
        try:
            _g0 = ik._gray(img, up)
            _n_small = sum(1 for b_ in blobs if b_.get("kind") == "head" and not b_.get("from_omr")
                           and 0.55 * b_["il"] <= (b_["box"][3] - b_["box"][1]) < 0.86 * b_["il"]
                           and ik._stem_dir(_g0, b_["box"], b_["il"]))
            if _n_small >= 4:
                from omr_bridge.audiveris_runner import small_heads_omr
                _so = small_heads_omr(_g0, omr, sheet)      # 파일 이름만 장 번호, 안은 한 장짜리
                if _so:
                    score._omr_small_path, score._omr_small_sheet = _so, 1
                    blobs = ik.find_unrecognized(img, omr, groups, score, up)
                    notes.append("작은 음표가 섞인 악보라 작은 머리를 한 번 더 찾아 보탰습니다")
        except Exception:
            pass
        # [v4.00] 글자(Fine·D.C. 등) 상자 안의 '머리'는 글자 조각 — 음표 제안에서 뺀다(성가 465번: Fine의 F가 16분음표로)
        _tb = ik._text_boxes(list(ctx.get("text_items") or []) + list(ctx.get("header_items") or []), min_chars=1)
        if _tb:
            for b_ in blobs:
                if b_.get("kind") == "head":
                    cx_, cy_ = (b_["box"][0] + b_["box"][2]) / 2.0, (b_["box"][1] + b_["box"][3]) / 2.0
                    if any(a <= cx_ <= c and b <= cy_ <= d for a, b, c, d in _tb):
                        b_["kind"] = "other"
        _gkb = getattr(score, "_gugak_boxes", None) or []          # [v4.52] 국악식 박자표 음표 자리는 빼기
        if _gkb:
            def _in_gugak(b_):
                cx_ = (b_["box"][0] + b_["box"][2]) / 2.0
                il_ = b_.get("il") or 20.0
                return any(b_.get("line") == ln and b_.get("staff_no") == sn and
                           bb[0] - 0.8 * il_ <= cx_ <= bb[0] + bb[2] + 0.8 * il_ for ln, sn, bb in _gkb)
            blobs = [b_ for b_ in blobs if not _in_gugak(b_)]
        ik.attach_to_score(score, blobs, ctx.get("barlines"))
        score.ink_blobs = blobs
        try:
            ik.fix_tail_double_dots(score, blobs, ik._gray(img, up))                    # [v6.71]
        except Exception:
            pass
        score.suggestions = ik.make_suggestions(score, blobs, img, groups, up)
        n_sl = ik.recover_slurs(score, omr, groups)
        if n_sl:
            notes.append(f"Audiveris가 찾았지만 음표에 잇지 않은 이음줄 {n_sl}개를 넣었습니다")
        done = ik.auto_apply(score)
        if done:
            notes.append(f"인식되지 않은 음표 {len(done)}개를 찾아 자동으로 넣었습니다(넣으면 마디가 정확히 "
                         "맞는 경우만): " + ", ".join(q["text"] for q in done))
        notes += ik.recover_whole_notes(score, ik._gray(img, up), groups, ctx.get("staff_clefs"))   # [v4.00]
        # [v4.00] 낭송 마디(한 줄에 마디가 여럿이어도): 온음표가 있는데 읽히지 않은 음표 머리가 더 있다
        # — 4/4 이하에서 온음표는 마디를 다 채우므로 남는 머리는 낭송 뒤의 가락(성가 71번 7·8·10마디)
        _nf = 0
        for m_ in score.measures:
            if getattr(m_, "free_meter", False) or not getattr(score, "time_sig_known", True):
                continue
            if ed._capacity_of(score, m_) > 4.01:
                continue
            # 낭송은 한 줄짜리 노래 악보의 것 — 피아노 악보의 온음표 화음을 낭송으로 보지 않게(교회 53마디)
            if len((groups or {}).get(m_.system) or []) != 1 \
                    or len({(e.staff_no, e.voice_no) for e in m_.elements}) != 1 \
                    or any(getattr(e, "chord_group", -1) not in (-1, None) for e in m_.elements):
                continue
            for e_ in m_.elements:
                if e_.kind == "note" and e_.duration_base == 1 and not e_.is_grace:
                    ysg = (groups or {}).get(m_.system) or []
                    if e_.staff_no - 1 >= len(ysg):
                        continue
                    il_ = (ysg[e_.staff_no - 1][4] - ysg[e_.staff_no - 1][0]) / 4.0
                    if any(b.get("kind") == "head" and b.get("measure") == m_.number
                           and b.get("staff_no") == e_.staff_no and (b["box"][3] - b["box"][1]) >= 0.72 * il_
                           for b in blobs):
                        m_.free_meter = True
                        _nf += 1
                        break
        # [v4.70] 낭송 마디 두 가지 더(한 줄 노래 악보):
        #   · 온음표 하나뿐인 마디가 박자보다 길고 겹세로줄·끝세로줄로 닫힘(성가 318번 1마디: 사제 낭송 F 온음표,
        #     겹세로줄 뒤 2/4)
        #   · 온음표가 온음표(또는 2분음표)와 붙임줄로 이어지고 마디가 넘침(성가 420번 12마디: 시편 낭송음)
        for m_ in score.measures:
            if getattr(m_, "free_meter", False) or not getattr(score, "time_sig_known", True):
                continue
            if len((groups or {}).get(m_.system) or []) != 1 or len({e.voice_no for e in m_.elements}) != 1:
                continue
            st_ = ed.validate(score).get(m_.number)
            if not st_ or st_[0] != "over":
                continue
            es_ = [e for e in m_.elements if not e.is_grace]
            lone_whole = len(es_) == 1 and es_[0].kind == "note" and es_[0].duration_base == 1 \
                and m_.end_barline in ("double", "final", "repeat_end")
            tied_whole = any(e.kind == "note" and e.duration_base == 1 and e.tie_start for e in es_) and \
                any(e.kind == "note" and e.duration_base in (1, 2) and e.tie_stop for e in es_)
            if lone_whole or tied_whole:
                m_.free_meter = True
                _nf += 1
        if _nf:
            notes.append(f"낭송 마디(온음표 뒤에 가락이 이어짐) {_nf}마디는 박자 검사를 하지 않습니다")
        # [v4.00] 낭송 마디에 붙은 박자 바뀜은 다음 마디 것이다(낭송 뒤 세로줄 다음에 찍힌 박자표 — 성가 71번 10→11마디)
        _ms = sorted(score.measures, key=lambda q: q.number)
        for i_, m_ in enumerate(_ms[:-1]):
            if getattr(m_, "free_meter", False) and getattr(m_, "time_sig_change", None) \
                    and not getattr(_ms[i_ + 1], "time_sig_change", None) \
                    and not getattr(_ms[i_ + 1], "free_meter", False):
                _ms[i_ + 1].time_sig_change = m_.time_sig_change
                _ms[i_ + 1].ts_printed = getattr(m_, "ts_printed", None)
                m_.time_sig_change = None
                m_.ts_printed = None
        # [v4.61] 기둥 위 가짜 쉼표는 빠진 음 넣기 전에 지운다(실수 5마디: 가짜 쉼표가 빠진 16분 둘 자리를 메워
        # 마디가 '맞는' 것처럼 보였다 — 먼저 지워야 빠진 음을 찾아 넣을 수 있다)
        notes += ik.drop_rests_on_stems(score, groups)                                 # [v4.51] 기둥 위 가짜 쉼표
        notes += ik.drop_offstaff_rests(score, groups, ik._gray(img, up))                                 # [v4.70] 오선 밖 가짜 쉼표
        try:                                                                         # [v4.70] 통째로 놓친 2분음표
            blobs.extend(ik.find_hollow_heads(score, ik._gray(img, up), groups, ctx.get("barlines")))
        except Exception:
            pass
        notes += ik.recover_dropped_notes(score, blobs, ik._gray(img, up), groups)     # [v3.90]
        try:
            from omr_bridge import whole_notes as _wn
            _wn.split_staves(score, ik._gray(img, up), groups, ctx.get("staff_left") or {})
            for _mg in score.measures:                                  # [v10.02] 코다 뒤에 다시 찍은 음자리표·조표의 잉크는 음표가 아니다
                if getattr(_mg, "staff_gap", None):
                    _yg = groups[_mg.system]
                    blobs[:] = [b_ for b_ in blobs if not (_yg[0][0] - 60 < (b_["box"][1] + b_["box"][3]) / 2.0 < _yg[-1][4] + 60
                                                           and _mg.staff_gap[0] < (b_["box"][0] + b_["box"][2]) / 2.0 < _mg._src_bounds[0])]
            from omr_bridge import grace_ink as _gin0
            _gin0.sync(score, ik._gray(img, up), groups, blobs)                # 빔 꾸밈음을 음표로 읽은 것은 빠진 음을 채우기 전에 지운다
            from omr_bridge import finetune as _ft4
            _ft4.fix_stem_barlines(score, ik._gray(img, up), groups, ctx.get("barlines"), blobs)       # [v10.03]
            _ft4.trim_flagged_quarters(score, ik._gray(img, up), groups)
            _ft4.split_second_pair(score, ik._gray(img, up), groups)                       # [v10.03]
            _nsc = _ft4.complete_stem_chords(score, ik._gray(img, up), groups)              # [v10.03]
            if _nsc:
                notes.append("한 기둥에 걸린 빠진 화음 머리를 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nsc))
            _nwn = _wn.fix(score, ik._gray(img, up), groups, ctx.get("barlines"))         # [v10.02]
            if _nwn:
                notes.append("빠진 온음표(화음)를 원본에서 찾아 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nwn))
        except Exception:
            import traceback
            traceback.print_exc()
        notes += ik.fill_empty_measures(score, ik._gray(img, up), groups)              # [v6.50]
        try:
            notes += ik.fix_staff_key_disagreement(score, omr, groups, sheet)          # [v8.20] 보표마다 다른 조표
        except Exception:
            import traceback
            traceback.print_exc()
        _mk = ik.fix_midline_key(score, ik._gray(img, up), groups)                     # [v6.71]
        if _mk:
            notes.append(f"줄 가운데에서 바뀐 조표를 {', '.join(map(str, _mk))}마디로 옮겼습니다")
        notes += ik.recover_arcs(score, ik._gray(img, up), groups)                     # [v4.00] 붙임줄·이음줄
        notes += ik.recover_accidentals(score, ik._gray(img, up), groups)              # [v3.90]
        notes += ik.breath_marks_from_omr(score, omr, groups, sheet)                   # [v4.51] Audiveris가 읽은 숨표
        try:
            notes += ik.staccato_from_omr(score, omr, groups, sheet)                   # [v6.83] 잇지 않은 스타카토
            notes += ik.recover_accents(score, ik._gray(img, up), groups)              # [v7.00] 놓친 악센트
            ik.dot_offsets_from_omr(score, omr, sheet)                                  # [v6.83] 점 가로 자리
            notes += ik.orphan_rests_from_omr(score, omr, groups, sheet)               # [v6.83] 마디에 안 넣은 쉼표
        except Exception:
            import traceback
            traceback.print_exc()
        try:
            ik.snap_measure_rests(score, ik._gray(img, up), groups)                    # [v6.74] 온마디 쉼표 자리
        except Exception:
            pass
        try:
            notes += ik.wedges_from_omr(score, omr, groups, sheet)                     # [v6.73] 내보내기에서 빠진 쐐기
        except Exception:
            pass
        notes += ik.recover_breath_marks(score, ik._gray(img, up), groups)             # [v3.90]
        notes += ik.recover_fermatas(score, ik._gray(img, up), groups)                 # [v4.60]
        try:
            ik.detect_tail_final(score, ik._gray(img, up), groups, ctx.get("barlines"))   # [v3.90]
            ik.detect_staff_tails(score, ik._gray(img, up), groups, ctx.get("barlines"))  # [v6.74] 예고 조표·박자표
        except Exception:
            pass
        # [v2.54] 화음 속 먼 같은 음 떼기(+빔 증거면 8분 빔) — 자동 보완이 Audiveris가 빼 둔 머리를 앞 화음에
        # 붙이는 경우까지 보도록 자동 보완 뒤에
        notes += ik.split_far_unisons(score, blobs)
        try:
            notes += ik.split_two_stem_seconds(score, ik._gray(img, up), groups)   # [v7.00] 기둥이 따로인 2도 '화음'
        except Exception:
            import traceback
            traceback.print_exc()
        notes += ik.apply_orphan_flags(score, omr, sheet)   # [v2.56] 읽은 꼬리를 길이에(4분 → 8분 등)
        _nfl = ik.drop_slurs_on_flags(score, groups)   # [v7.42→v7.43] 음표 꼬리를 읽은 이음줄(길이 고치기 앞)
        if _nfl:
            notes.append(f"음표 꼬리를 잘못 읽은 이음줄 {_nfl}개를 뺐습니다")
        ik.drop_far_rests(score, groups)                                               # [v8.25] 가사 줄의 쉼표
        ik.refresh_unexplained(score)                                                  # [v7.41] 쓴 머리 빼고 다시 셈
        _col = ik.collapse_split_voices(score, groups)                                 # [v7.41] 쪼개진 성부 모으기
        ik.split_far_chord_groups(score, groups)                                     # [v8.10] 떨어진 화음 번호
        notes += ik.fix_unbeamed_quarters(score, ik._gray(img, up), groups)        # [v8.10] 놓친 빔
        notes += ik.fix_durations_by_ink(score, ik._gray(img, up), groups, blobs)   # [v3.62] 머리 속·점 수·꼬리로 길이 확인
        notes += ik.fix_overcounted_beams(score, ik._gray(img, up), groups)        # [v8.25] 굵은 8분 빔을 겹빔으로
        _mv = ik.fix_multivoice_flags(score, ik._gray(img, up), groups)              # [v7.43] 두 성부 마디 꼬리 수
        _rmv = ik.recover_multivoice_heads(score, blobs, ik._gray(img, up), groups)
        if _rmv:
            notes += ik.recover_accidentals(score, ik._gray(img, up), groups)      # 되살린 음의 임시표(♮ 등)
        _mv = sorted(set(_mv) | set(_rmv))
        _hok = ik.recover_heads_in_ok_measures(score, blobs, ik._gray(img, up), groups)   # [v7.71] 맞음 마디의 버린 머리
        if _hok:
            notes.append("박자는 맞았지만 버려진 음이 있던 마디에 그 음을 넣고 길이를 꼬리 수로 고쳤습니다: "
                         + ", ".join(f"{n}마디" for n in _hok))
        if _mv:
            notes.append("두 성부 마디의 음표 길이를 꼬리 수로 고쳤습니다: " + ", ".join(f"{n}마디" for n in _mv))
        _col_all = sorted(set(ik.finish_collapse(score, _col)) | set(getattr(score, "_collapsed_ok", []) or []))
        if _col_all:
            notes.append(f"여러 성부로 쪼개 읽은 마디를 한 성부로 모았습니다: {', '.join(map(str, _col_all))}마디")
        notes += ik.flatten_sequential_voices(score, ik._gray(img, up), groups, blobs)  # [v4.50] 앞뒤로 이어지는 두 성부
        notes += ik.move_trailing_to_lower_voice(score)                                # [v4.61] 아래 성부 뒷음
        notes += ik.recover_triplets(score, ik._gray(img, up), groups)                 # [v5.00] 놓친 셋잇단 3
        notes += ik.recover_triplets_multi(score, ik._gray(img, up), groups)           # [v8.22] 여러 묶음·아래 3
        _fud = ik.fix_under_dots(score, ik._gray(img, up), groups, ctx.get("text_items"))    # [v6.15] 셈점 놓침
        notes += _fud
        if any("코드 글자" in t for t in _fud):        # 가짜 머리를 지운 자리의 늘임표(231번 30마디)
            notes += ik.recover_fermatas(score, ik._gray(img, up), groups)
        notes += ik.recover_rests(score, ik._gray(img, up), groups)           # [v4.00] 읽히지 않은 쉼표
        try:
            notes += ik.recover_omr_rests(score, omr, groups, sheet)                   # [v7.92] 찾고도 버린 쉼표(.omr)
            notes += ik.recover_omr_events(score, omr, groups, sheet, ik._gray(img, up))                  # [v7.93] 찾고도 버린 음표·쉼표
            try:
                notes += ik.fix_pitch_by_ink(score, ik._gray(img, up), groups)           # [v9.02] 덧줄 음 한 칸
            except Exception:
                import traceback
                traceback.print_exc()
            notes += ik.recover_articulations_by_template(score, ik._gray(img, up), groups)  # [v7.94] 놓친 악센트
            try:
                notes += ik.recover_accents_fit(score, ik._gray(img, up), groups)        # [v9.02] 오선에 걸친 악센트
            except Exception:
                import traceback
                traceback.print_exc()
            ik.snap_rest_boxes(score, ik._gray(img, up), groups)                       # [v8.10] 네모 쉼표 높이
            notes += ik.normalize_side_rests(score, groups)                            # [v8.10] 겹친 쉼표만 다른 성부
            ik.tidy_hairpins(score, ik._gray(img, up), groups)                       # [v8.20] 겹친 쐐기·끝 늘리기
            notes += ik.detect_repeat_signs(score, ik._gray(img, up), groups)          # [v8.21] 도돌이 점
            try:
                notes += ik.recover_arcs_more(score, ik._gray(img, up), groups)          # [v8.30] 화음·짧은·줄 넘는 호
            except Exception:
                import traceback
                traceback.print_exc()
            try:
                notes += ik.recover_arcs_trace(score, ik._gray(img, up), groups)         # [v9.00] 선 따라가기
            except Exception:
                import traceback
                traceback.print_exc()
            _nct = ik.complete_chord_ties(score, ik._gray(img, up), groups)
            if _nct:
                notes.append(f"화음 붙임줄의 빠진 가닥 {_nct}개를 원본에서 찾아 넣었습니다")
            _nrt = ik.drop_rests_on_text(score, list(ctx.get("text_items") or []), groups)
            if _nrt:
                notes.append(f"글자(절 수 등)를 쉼표로 읽은 {_nrt}곳을 지웠습니다")
            ik.refine_diamond_heads(score, ik._gray(img, up), groups)                 # [v8.22] 마름모/타원 다시 보기
            ik.fill_required_accidentals(score, ik._gray(img, up), groups)                                       # [v8.20] 마디 안 되돌림 임시표
            _ndw = ik.drop_dynamics_in_words(score, list(ctx.get("text_items") or []) + list(ctx.get("header_items") or []))
            _ndw += ik.drop_dynamics_in_ink_words(score, ik._gray(img, up), groups)
            if _ndw:
                notes.append(f"글자(예: a tempo) 속 글자를 셈여림으로 읽은 {_ndw}곳을 지웠습니다")
            notes += ik.swap_rest_for_hidden_note(score, blobs, ik._gray(img, up), groups)  # [v8.10] 쉼표가 채운 자리
        except Exception:
            import traceback
            traceback.print_exc()
        try:                                   # [v7.14] 길이 고치기가 끝난 뒤 아직 '부족'한 마디에 남은 머리를 한 번 더
            # (성가 002 12마디: 빠진 2분음표를 처음 넣어 볼 때는 앞 8분음표가 아직 4분으로 읽혀 있어 모자란 양이 맞지 않았다)
            notes += ik.recover_dropped_notes(score, blobs, ik._gray(img, up), groups)
            # [v7.92] 성부를 앞뒤로 쪼갠 '부족' 마디는 한 성부로 모아 한 번 더(되살리지 못하면 성부를 되돌린다)
            _msv = ik.merge_sequential_voices(score, groups)
            if _msv:
                notes += ik.recover_dropped_notes(score, blobs, ik._gray(img, up), groups)
                _rv = ed.validate(score)
                for _e, _v in _msv:
                    _mm = next((q for q in score.measures if _e in q.elements), None)
                    if _mm is None or (_rv.get(_mm.number) or ("",))[0] not in ("ok", "anacrusis", "time_change"):
                        _e.voice_no = _v
            notes += ik.fill_triplet_gaps(score, blobs, groups, ik._gray(img, up))  # [v7.32] 셋잇단 빠진 음·쉼표
            notes += ik.split_two_voices_by_stems(score, ik._gray(img, up), groups)  # [v8.20] 기둥 방향 두 성부+네모 쉼표
            _srs = ik.recover_side_rests(score, omr, groups, sheet)                   # [v8.10] 다른 성부의 쉼표
            if _srs:
                notes += _srs
                ik.snap_rest_boxes(score, ik._gray(img, up), groups)
            if ik.promote_heads_under_lyrics(score, blobs, ik._gray(img, up), groups):   # [v7.22] 가사와 겹친 머리
                notes += ik.recover_dropped_notes(score, blobs, ik._gray(img, up), groups)
        except Exception:
            import traceback
            traceback.print_exc()
        try:
            notes += ik.recover_offstaff_whole_rests(score, ik._gray(img, up), groups)   # [v7.00]
        except Exception:
            import traceback
            traceback.print_exc()
        try:
            try:
                notes += ik.drop_stem_tip_heads(score, groups)              # [v9.43]
                from omr_bridge import source_extras as _sx
                from omr_bridge import grace_ink as _gin1
                from omr_bridge import finetune as _ft3
                _ft3.fill_triplet(score, blobs, ik._gray(img, up), groups)   # [v10.02]
                _gin1.sync(score, ik._gray(img, up), groups, blobs)                # [v10.02] 빔으로 묶인 꾸밈음을 먼저 바로잡는다
                _ngh = _sx.drop_grace_beam_halves(score, blobs, ik._gray(img, up), groups)           # [v9.60]
                if _ngh:
                    notes.append("꾸밈음 빔을 2분음표로 읽은 것을 지웠습니다: " + ", ".join(f"{q_}마디" for q_ in _ngh))
                notes += ik.reread_measures(score, blobs, img, groups, up)  # [v9.20] 빠진 머리가 남은 마디 처음부터 다시
            except Exception:
                import traceback
                traceback.print_exc()
            try:
                notes += ik.reread_with_rests(score, blobs, img, groups, up)     # [v9.50] 쉼표까지 빠진 마디
                _nft = _sx.drop_false_triplets(score, blobs, img, groups, up)    # [v9.60]
                if _nft:
                    notes.append("원본에 3이 없는 셋잇단을 풀고 길이를 바로잡았습니다: " + ", ".join(f"{q_}마디" for q_ in _nft))
                notes += ik.reread_voices(score, blobs, img, groups, up)    # [v9.30] 화음·두 성부·우연히 맞은 마디
            except Exception:
                import traceback
                traceback.print_exc()
            notes += ik.refit_ok_measures(score, blobs, img, groups, up)    # [v7.00] 우연히 맞은 마디의 꼬리·빠진 음
            notes += ik.recount_flags_ok(score, ik._gray(img, up), groups, blobs)  # [v7.00] 우연히 맞은 마디의 꼬리 수
        except Exception:
            import traceback
            traceback.print_exc()
        # [v2.70 P-1] 숨은 다른 성부 음(머리 반대쪽으로 설명 안 되는 기둥) → 표시 + 그 마디를 '쉼표 생략'으로 봐주지 않음
        hid = ik.find_hidden_voice_stems(score, ik._gray(img, up), groups, ctx.get("barlines"))
        for h in hid:
            blobs.append(h)
            mm = next((m_ for m_ in score.measures if m_.number == h["measure"]), None)
            if mm is not None:
                uh = dict(getattr(mm, "unexplained_heads", None) or {})
                uh[h["staff_no"]] = uh.get(h["staff_no"], 0) + 1
                mm.unexplained_heads = uh
        if hid:
            notes.append("같은 자리에 기둥 방향이 반대인 다른 성부 음이 숨어 있는 것 같습니다(머리 미인식): "
                         + ", ".join(f"{h['measure']}마디" for h in hid)
                         + " — 원본의 주황 표시 자리에서 그 음 머리를 두 번 클릭해 넣으세요")
        ik.assign_stem_dirs(score, img, groups, up)          # 자동 보완으로 들어온 음까지 다시
        graces = ik.find_graces(score, img, groups, omr, up)
        # [v2.11] 꾸밈음은 6가지 모양 검사를 모두 통과한 것만 찾고, 시험 악보에서 오탐이 없어 바로 넣는다
        # (잘못 들어간 것은 선택 후 삭제). 꾸밈음은 박자를 차지하지 않아 마디 검사로는 확인할 수 없다.
        for q in graces:
            el = ik.accept_suggestion(score, q)
            el.auto_added = True
        if graces:
            notes.append(f"앞꾸밈음 {len(graces)}개를 찾아 넣었습니다(잘못 들어간 것은 선택 후 삭제): "
                         + ", ".join(q["text"] for q in graces))
        try:                                                # [v8.10] find_graces가 못 찾은 작은 머리 꾸밈음(빔 묶음 등)
            notes += ik.recover_grace_notes(score, blobs, ik._gray(img, up), groups)
        except Exception:
            import traceback
            traceback.print_exc()
        # [v8.20] 제안한 뒤 다른 단계가 그 자리 음을 넣었으면 제안은 지운다(같은 머리에 주황 원이 겹쳐 뜸)
        def _taken(q):
            b_ = q.get("blob") or {}
            bx = b_.get("box")
            if not bx or q.get("kind") == "grace":
                return False
            cx_, cy_, il_ = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0, b_.get("il") or 20.0
            return any(e.kind == "note" and e.src_bbox and e is not q.get("element")
                       and abs(e.src_bbox[0] + e.src_bbox[2] / 2.0 - cx_) < 0.6 * il_
                       and abs(e.src_bbox[1] + e.src_bbox[3] / 2.0 - cy_) < 0.6 * il_
                       for m_ in score.measures for e in m_.elements)
        score.suggestions = [q for q in score.suggestions if not _taken(q)]
        try:
            notes += ik.complete_triplets_from_suggestions(score, ik._gray(img, up), groups)   # [v8.20]
        except Exception:
            import traceback
            traceback.print_exc()
        try:                                                # [v9.30] 원본에서 잰 자리에 그리기
            try:
                from omr_bridge import source_shapes as _ssj
                _ssj.join_shared_stems(score, ik._gray(img, up), groups)             # [v9.70]
            except Exception:
                import traceback
                traceback.print_exc()
            notes += ik.link_unbeamed_pairs(score, ik._gray(img, up), groups)        # [v9.41]
            notes += ik.fix_inner_beam_levels(score, ik._gray(img, up), groups)      # [v9.71]
            notes += ik.fix_flags_under_text(score, ik._gray(img, up), groups)       # [v9.42]
            notes += ik.recover_covered_sharps(score, ik._gray(img, up), groups)     # [v9.44]
            notes += ik.recover_trailing_rests(score, ik._gray(img, up), groups)     # [v9.44]
            _ssj.join_shared_stems(score, ik._gray(img, up), groups)                 # [v9.70] 빔을 이은 뒤 한 번 더
            ik.refine_beam_lines(score, ik._gray(img, up), groups)                   # [v9.44]
            ik.mark_key_cancellations(score, ik._gray(img, up), groups)              # [v9.44]
            ik.find_line_edge_marks(score, ik._gray(img, up), groups)                # [v9.45]
            _nfr = ik.drop_far_rests(score, groups)                                  # [v9.45] 나중 단계에서 들어온 가사 줄 쉼표
            _npt = _sx.add_printed_triplets(score, ik._gray(img, up), groups)        # [v9.62]
            if _npt:
                notes.append("원본에 3이 찍힌 셋잇단을 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _npt))
            ik.measure_time_sig_x(score, ik._gray(img, up), groups)
            ik.measure_tuplet_pos(score, ik._gray(img, up), groups)
            ik.measure_midline_ts_x(score, ik._gray(img, up), groups)
            _nbr, _ndy = _sx.breaths_from_pdf(score, ctx.get("pdf_breaths"), ik._gray(img, up), groups)      # [v9.62]
            if _nbr:
                notes.append(f"PDF 글자 층에서 빠진 숨표(,) {_nbr}개를 넣었습니다")
            notes += [f"{q_}마디 숨표와 붙은 셈여림 {k_}를 넣었습니다" for q_, k_ in _ndy]
            _nut = _sx.clear_unprinted_triplets(score, ik._gray(img, up), groups)
            if _nut:
                notes.append("원본에 3이 없는 셋잇단을 풀었습니다: " + ", ".join(f"{q_}마디" for q_ in _nut))
            from omr_bridge import source_shapes as _ss                                # [v9.70]
            _gq2 = ik._gray(img, up)
            _sf = _ss.staccato_to_fermata(score, _gq2, groups)
            if _sf:
                notes.append("스타카토로 읽힌 늘임표를 바로잡았습니다: " + ", ".join(f"{q_}마디" for q_ in _sf))
            from omr_bridge import source_extras as _sx                              # [v9.73]
            for _fn, _msg in ((_sx.drop_false_added_notes, "글자를 음표로 되살린 것을 지웠습니다"),          # [v9.74]
                              (_sx.add_diamond_chord_heads, "마름모 화음에서 놓친 머리를 넣었습니다")):
                _r = _fn(score, ik._gray(img, up), groups)
                if _r:
                    notes.append(_msg + ": " + ", ".join(f"{q_}마디" for q_ in _r))
            _ncv = _sx.compose_second_voice(score, ik._gray(img, up), groups)        # [v9.73]
            if _ncv:
                notes.append("빠져 있던 성부를 원본에서 모아 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _ncv))
            for _fn in (_ss.measure_cue_heads, _ss.measure_hairpins, _ss.find_offstaff_rests, _ss.hide_unprinted_tuplets,
                        _ss.measure_gugak_time_x):
                try:
                    _fn(score, _gq2, groups)
                except Exception:
                    import traceback
                    traceback.print_exc()
            _sx.marks_from_pdf(score, ctx.get("pdf_glyphs"), groups, _gq2)          # [v9.71]
            _sx.measure_tenutos(score, _gq2, groups)                                 # [v9.71]
            _sx.join_continuing_voices(score)                                        # [v9.73]
            _nov = _sx.add_opposite_voice(score, ik._gray(img, up), groups)          # [v9.73]
            if _nov:
                notes.append("같은 자리의 다른 성부 음을 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nov))
            _sx.find_tip_staccatos(score, ik._gray(img, up), groups)                 # [v9.73]
            _fdy = _sx.drop_false_dynamics(score, ik._gray(img, up), groups)         # [v10.0]
            if _fdy:
                notes.append("글자를 셈여림으로 읽은 것을 지웠습니다: " + ", ".join(f"{q_}마디 {k_}" for q_, k_ in _fdy))
            _npd = _sx.find_plain_dynamics(score, ik._gray(img, up), groups)         # [v9.73]
            if _npd:
                notes.append("놓친 셈여림을 넣었습니다: " + ", ".join(f"{q_}마디 {k_}" for q_, k_ in _npd))
            _sx.measure_tail_key(score, _gq2, groups)                                # [v9.73]
            _sx.dots_from_ink(score, ik._gray(img, up), groups)                      # [v9.60] 이하 원본 자리 재기
            _sx.find_clef_eights(score, ik._gray(img, up), groups)
            _sx.find_ink_lyric_dashes(score, ik._gray(img, up), groups, ctx.get("lyric_tokens"))
            _sx.measure_volta_ends(score, ik._gray(img, up), groups)
            _sx.measure_tail_ts(score, ik._gray(img, up), groups)
            for _dm, _d0, _d1 in _sx.check_compound_dynamics(score, ik._gray(img, up), groups):
                notes.append(f"{_dm}마디 셈여림을 원본대로 고쳤습니다: {_d0} → {_d1}")
            _ss.assign_dots(score, _gq2, groups)
            _ss.measure_key_xs(score, _gq2, groups, ctx.get("staff_clefs") or {})
            _sx.measure_brace(score, ik._gray(img, up), groups, ctx.get("staff_left") or {}, ctx.get("staff_parts") or {})
            from omr_bridge import glyph_sync as _gsb
            _gsb.brace_shapes(score, ik._gray(img, up), groups, ctx.get("staff_left") or {}, ctx.get("staff_parts") or {})      # [v10.10]
        except Exception:
            import traceback
            traceback.print_exc()
        # [v9.20] 뒤에서 되살린 음의 임시표 — 첫 검사 때는 그 음이 없었다(교과서 72f28ed5 19·27마디 파♯)
        try:
            _nsw = _sx.find_small_whole_notes(score, ik._gray(img, up), groups)      # [v9.71]
            if _nsw:
                notes.append("작게 찍힌 위 성부의 온음표를 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nsw))
            _nfg = _sx.drop_flag_graces(score, groups)                               # [v9.71]
            if _nfg:
                notes.append("음표 꼬리를 꾸밈음으로 읽은 것을 지웠습니다: " + ", ".join(f"{q_}마디" for q_ in _nfg))
            _nua = _sx.drop_unprinted_accidentals(score, ik._gray(img, up), groups)  # [v9.71]
            if _nua:
                notes.append("원본에 없는 임시표를 지웠습니다: " + ", ".join(f"{q_}마디" for q_ in _nua))
            notes += ik.recover_accidentals(score, ik._gray(img, up), groups)
            notes += ik.recover_fermatas(score, ik._gray(img, up), groups)
        except Exception:
            import traceback
            traceback.print_exc()
        # [v9.01] 호 찾기 두 번째 차례 — 첫 차례 뒤에 되살린 음(놓친 음·꾸밈음)에 걸린 호를 찾는다
        #         (3438 12마디: 점2분음을 나중에 되살려 첫 차례에는 붙임줄의 시작음이 없었다)
        try:
            _n_before = len(score.arcs)
            ik.recover_arcs_more(score, ik._gray(img, up), groups)
            ik.recover_arcs_trace(score, ik._gray(img, up), groups)
            if len(score.arcs) > _n_before:
                ik.complete_chord_ties(score, ik._gray(img, up), groups)
                notes.append(f"나중에 되살린 음에 걸린 붙임줄·이음줄 {len(score.arcs) - _n_before}개를 원본에서 찾아 넣었습니다")
        except Exception:
            import traceback
            traceback.print_exc()
        try:
            _nla = ik.drop_letter_arcs(score, groups)                                    # [v9.10] 코드 글자를 읽은 가짜 호
            if _nla:
                notes.append(f"코드 이름·가사 글자를 이음줄로 읽은 것 {_nla}개를 지웠습니다")
            ik.recover_short_ties(score, ik._gray(img, up), groups)                     # [v9.45]
            _sx.split_bridged_arcs(score, ik._gray(img, up), groups)                    # [v9.60]
            notes += ik.recover_arcs_ink(score, ik._gray(img, up), groups)              # [v9.10] 남은 호 모양 선에서 출발
        except Exception:
            import traceback
            traceback.print_exc()
        rest = [q for q in score.suggestions if q.get("kind") != "grace"]
        if rest:
            notes.append(f"인식되지 않은 음표 {len(rest)}개를 찾아 주황색 '제안 음표'로 표시했습니다 — "
                         "클릭한 뒤 Enter로 넣기, Delete로 무시: " + ", ".join(q["text"] for q in rest))
        try:                                                # [v6.70] 국악 악보의 요성(물결선) 자동으로 넣기
            _ys = ik.auto_sigimsae(score, ik._gray(img, up), groups, blobs,
                                     list(ctx.get("lyric_tokens") or []) + list(ctx.get("text_items") or []))
            if _ys:
                notes.append(f"국악 시김새 요성(떠는 소리, 물결선) {_ys}개를 원본 모양 그대로 넣었습니다")
        except Exception:
            import traceback
            traceback.print_exc()
        try:                                                # [v8.10] 음 사이 물결선(국악 악보는 시김새가 맡음)
            if True:                                       # [v9.71] 국악 악보도: 시김새로 붙지 않은 음 사이 물결선(교과서 abde1669·5e22f5aa)
                _nwv = ik.recover_wavy_glissandos(score, ik._gray(img, up), groups)
                if _nwv:
                    notes.append(f"음 사이의 물결선 {_nwv}개를 물결 글리산도로 넣었습니다")
                from omr_bridge import finetune as _ft6
                _nsw = _ft6.short_wavy_glissandos(score, ik._gray(img, up), groups)    # [v10.03]
                if _nsw:
                    notes.append("이웃한 두 음 사이의 짧은 물결을 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nsw))
        except Exception:
            import traceback
            traceback.print_exc()
        try:                                                # [v6.20] 그림에서 찾은 가사 줄
            from omr_bridge import text_locator as _tl
            _lb = _tl.lyric_bands(ik._gray(img, up), ctx)
        except Exception:
            _lb = []
        try:
            notes += ik.drop_fermatas_in_lyrics(score, omr, sheet, _lb)      # [v7.00] 가사 글자를 읽은 늘임표
            notes += ik.drop_articulations_in_lyrics(score, _lb)              # [v7.21] 가사 글자를 읽은 악센트 등
            notes += ik.drop_tuplets_in_lyrics(score, omr, sheet, _lb)        # [v7.32] 가사 글자를 읽은 셋잇단 3
            _nls = ik.drop_slurs_in_lyrics(score, omr, groups, sheet, _lb)   # [v7.00] 가사 글자를 읽은 이음줄
            if _nls:
                notes.append(f"가사 글자를 잘못 읽은 이음줄 {_nls}개를 뺐습니다")
        except Exception:
            import traceback
            traceback.print_exc()
        ik.mark_text_blobs(blobs, list(ctx.get("text_items") or []) + list(ctx.get("header_items") or []),
                           ctx.get("lyric_tokens"), _lb)    # [v4.10] 글자 자리는 붓 후보에서 뺀다
        try:
            ik.mark_nonmusic_blobs(blobs, ik._gray(img, up), groups)    # [v6.50] 음악 기호만 표시
        except Exception:
            import traceback
            traceback.print_exc()
        other = [b for b in blobs if b["kind"] not in ("head", "text", "done") and b.get("measure") is not None]
        if other:
            notes.append(f"그 밖에 인식되지 않은 기호로 보이는 곳 {len(other)}군데를 원본에 주황 점선으로 "
                         "표시했습니다 — 주황 점선을 클릭하면 붓이 그 자리를 읽어 넣을 기호 후보를 보여 줍니다")
    except Exception:
        import traceback
        traceback.print_exc()                      # 부가 기능 — 실패해도 불러오기는 계속
    # [v2.30] 불러온 그대로의 음높이·길이·자리를 적어 둔다 — 바뀌지 않은 음만 원본 기하(곡선·빔·기둥)를 쓴다
    for m in score.measures:
        for e in m.elements:
            e._orig = (e.step, e.octave, e.duration_base, e.src_x)
    # [v3.00] PDF 글자 중 코드 이름(보표 바로 위, 코드 문법) → 음에 붙은 코드(e.harmony). 일반 글자에서는 뺀다
    text_items = list(ctx.get("text_items") or [])
    # [v3.20] 글자 층이 없는 그림 악보: 코드 글자를 직접 찾아 읽는다(이 PC에 Tesseract가 있을 때)
    # [v4.54] 머리글(제목·작사·'원어:' 등)만 글자이고 코드는 그림인 PDF도 있다(그대를 사랑해 1쪽: 글자 층에 코드가
    # 하나도 없는데 머리글이 있어 글자 인식을 건너뛰었고, 글자 층이 빈 2쪽만 코드가 나왔다) → 코드 모양 글자가 없으면 읽는다
    from score.chords import is_chord_text as _is_ch
    # 가사 글자도 '원어:'·'발음:' 같은 줄 이름표만 있으면 가사 글자 층이 없는 것으로 본다
    # [v6.00] AI 글자 읽기(암호문으로 켠 경우·저장분이 있는 경우만): 가사·코드·곡 정보 — 자리는 원본에서 찾는다
    _ai = None
    try:
        from omr_bridge import ai_apply
        _n_pdf_ch = sum(1 for it in text_items if (it.get("text") or "").strip()[:1].isupper()
                        and _is_ch((it.get("text") or "").strip()))
        _ai = ai_apply.run(score, img, ctx, il, sheet, has_pdf_chords=_n_pdf_ch >= 2)
    except Exception:
        import traceback
        traceback.print_exc()
    if _ai:
        try:                                               # [v10.05] AI가 준 코드 자리를 원본에서 확인한다
            from omr_bridge import rebuild as _rbs, ink_check as _iks2
            _ai["chord_items"] = _rbs.snap_ai_chords(_ai["chord_items"], _iks2._gray(img, ctx.get("_upscale_factor") or 1.0), il)
        except Exception:
            import traceback
            traceback.print_exc()
        text_items = text_items + _ai["chord_items"]
        notes += _ai["notes"]
        score.ai_report = _ai["report"]
    _lyr = [t_ for t_ in (ctx.get("lyric_tokens") or []) if not (t_.get("text") or "").rstrip().endswith(":")]
    if len(_lyr) < 6 and not any(_is_ch((it.get("text") or "").strip()) for it in text_items):
        try:
            from omr_bridge import ocr_data, chord_ocr, ink_check as ik_c
            tess = ocr_data.find_tesseract()
            if tess:
                g_ = ik_c._gray(img, ctx.get("_upscale_factor", 1.0) or 1.0)   # 인식 좌표의 회색 그림
                text_items = text_items + chord_ocr.find_chords(g_, score, ctx.get("staff_groups") or {}, il, tess)
            else:
                score.ocr_missing = True       # [v4.30] 그림 악보인데 글자 인식 도구가 없다 → 화면에서 한 줄로 알린다
                # [v8.32] 읽지는 못해도 글자 자리는 찾아 둔다 — 오인식 표시·일괄 검증에서 음악 기호로 세지 않게
                g_ = ik_c._gray(img, ctx.get("_upscale_factor", 1.0) or 1.0)
                score.unread_text = chord_ocr.find_text_boxes(g_, score, ctx.get("staff_groups") or {}, il)
                for b_ in (locals().get("blobs") or []):
                    bx0_, by0_, bx1_, by1_ = b_["box"]
                    if any(bx0_ < t_["x1"] + 0.3 * il and bx1_ > t_["x0"] - 0.3 * il
                           and by0_ < t_["y"] + 0.6 * t_["h"] and by1_ > t_["y"] - 0.6 * t_["h"]
                           for t_ in score.unread_text):
                        b_["kind"] = "text"
                if score.unread_text:
                    notes.append(f"그림 글자(코드 이름·빠르기 등) {len(score.unread_text)}곳은 글자 인식 도구가 없어 "
                                 "읽지 못했습니다 — 오인식 표시에서는 뺐습니다")
        except Exception:
            import traceback
            traceback.print_exc()
    # [v10.30] 첫 줄의 코드 이름들('G D Em Bm C G')을 제목 한 줄로 읽어 가운데에 몰아 찍던 것 — 코드로 되돌린다(너에게 난 나에게 넌 3쪽)
    _hd = [it for it in (ctx.get("header_items") or []) if len((it.get("text") or "").split()) >= 3
           and all(w_[0].isupper() and _is_ch(w_) for w_ in it["text"].split())]
    if _hd:
        ctx["header_items"] = [it for it in ctx["header_items"] if not any(it is q_ for q_ in _hd)]
    try:                                                   # [v10.30] 빠졌거나 일부만 읽힌 코드 이름을 글자 모양으로 채운다
        from omr_bridge import chord_shapes as _csh, ink_check as _ikc
        text_items, _ncs = _csh.complete(_ikc._gray(img, ctx.get("_upscale_factor", 1.0) or 1.0), score, ctx.get("staff_groups") or {}, text_items)
        # 코드 이름 줄을 빠르기말 한 줄로도 읽어 둔 것('B m C7'·'C/E')은 뺀다 — 코드로 그린다
        _sure = [it for it in text_items if it.get("sure")]
        if _sure and ctx.get("header_items"):
            ctx["header_items"] = [it for it in ctx["header_items"] if it.get("x0") is None or it.get("kind") not in ("tempo", "text") or "=" in (it.get("text") or "")
                                   or sum(max(0.0, min(it["x1"], q_["x1"]) - max(it["x0"], q_["x0"])) for q_ in _sure if abs(q_["y"] - it["y"]) < 1.1 * il)
                                   < 0.45 * min(max(1.0, it["x1"] - it["x0"]), max([q_["x1"] - q_["x0"] for q_ in _sure if abs(q_["y"] - it["y"]) < 1.1 * il
                                                                                and q_["x1"] > it["x0"] and q_["x0"] < it["x1"]] or [1e9]))]
        if _ncs:
            notes.append(f"빠진 코드 이름 {len(_ncs)}개를 글자 모양으로 읽었습니다: " + ", ".join(_ncs[:8]))
    except Exception:
        import traceback
        traceback.print_exc()
    try:
        text_items, n_ch = attach_pdf_chords(score, text_items, ctx.get("staff_groups") or {}, il)
        if n_ch:
            n_ocr = sum(1 for m_ in score.measures for e_ in m_.elements
                        if (getattr(e_, "harmony", None) or {}).get("src") == "ocr")
            if n_ocr:
                notes.append(f"그림에서 기타 코드 {n_ocr}개를 읽었습니다(글자 인식) — 틀린 코드는 음을 고르고 K로 고치세요")
            n_aic = sum(1 for m_ in score.measures for e_ in m_.elements
                        if (getattr(e_, "harmony", None) or {}).get("src") == "ai")
            if n_ch - n_ocr - n_aic:
                notes.append(f"PDF 글자에서 기타 코드 {n_ch - n_ocr - n_aic}개를 읽었습니다")
    except Exception:
        import traceback
        traceback.print_exc()
    text_items = place_measure_numbers(score, text_items, ctx.get("staff_groups") or {}, ctx.get("staff_left") or {}, il, sheet)
    header_items = list(ctx.get("header_items") or []) + (_ai["header_items"] if _ai else []) + text_items
    # [v7.13] 종류(kind)가 빠진 글자 항목이 있으면 그리기에서 죽었다(천재교육 그리운 금강산 — KeyError: 'kind').
    # 글자 위치가 없는 항목은 버리고, 종류가 없으면 보통 글자로 본다
    header_items = [dict(it, kind=it.get("kind") or "text") for it in header_items
                    if isinstance(it, dict) and all(k in it for k in ("x0", "x1", "y", "h"))]
    try:
        from omr_bridge import glyph_sync as _gsh
        header_items = _gsh.drop_chord_headers(header_items)                                         # [v10.10]
        _gvt = ik._gray(img, ctx.get("_upscale_factor") or 1.0)
        _tv = _gsh.text_voltas(score, _gvt, header_items, ctx.get("staff_groups") or {})
        if _tv:
            from omr_bridge import source_extras as _sxv
            _sxv.measure_volta_ends(score, _gvt, ctx.get("staff_groups") or {})
            notes.append("놓친 볼타(반복 꺾쇠)를 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _tv))
        header_items = absorb_volta_numbers(score, header_items, ctx.get("staff_groups") or {}, il)   # [v6.72]
        from omr_bridge import source_shapes as _ssv, ink_check as _ikv
        _vf = _ssv.fix_volta_runs(score)                                                             # [v9.70]
        if _vf:
            notes.append("줄을 넘어 이어지는 볼타 번호를 바로잡았습니다: " + ", ".join(f"{q_}마디" for q_ in _vf))
        _gv = _ikv._gray(img, ctx.get("_upscale_factor") or 1.0)
        _ssv.measure_volta_labels(score, _gv, ctx.get("staff_groups") or {})
    except Exception:
        import traceback
        traceback.print_exc()
    # [v9.40] 그림으로만 찍힌 지시어(Fine·D.C.·rit.)·빠진 코드 이름·세뇨/코다를 찾고, 글자로 있는 이동 기호를 마디에 등록한다
    try:
        from omr_bridge import chord_ocr as _co, ink_check as _ikw, ocr_data as _od
        _gw = _ikw._gray(img, ctx.get("_upscale_factor", 1.0) or 1.0)
        _sg = ctx.get("staff_groups") or {}
        _cov = [(t_["x0"] - 2, t_["y"] - 0.75 * t_["h"], t_["x1"] + 2, t_["y"] + 0.75 * t_["h"]) for t_ in header_items]
        _cov += [(t_["x"] - 0.8 * t_["h"], t_["y"] - 0.8 * t_["h"], t_["x"] + 0.8 * t_["h"], t_["y"] + 0.8 * t_["h"])
                 for t_ in (ctx.get("lyric_tokens") or []) if t_.get("h") and t_.get("x") is not None]
        _chb = []
        for m_ in score.measures:
            for e_ in m_.elements:
                h_ = getattr(e_, "harmony", None) or {}
                if h_.get("x") is not None and h_.get("bw") and h_.get("bh"):
                    b_ = (h_["x"] - h_["bw"] / 2.0 - 2, h_["y"] - 0.7 * h_["bh"], h_["x"] + h_["bw"] / 2.0 + 2,
                          h_["y"] + 0.7 * h_["bh"])
                    _cov.append(b_)
                    _chb.append((h_.get("text") or h_.get("root") or "",) + b_)
                d_ = getattr(e_, "dynamic", None) or {}
                if d_.get("x") is not None and d_.get("y") is not None:
                    n_ = max(1, len(str(d_.get("key") or "")))
                    _cov.append((d_["x"] - (0.7 * n_ + 0.4) * il, d_["y"] - 1.3 * il,
                                 d_["x"] + (0.7 * n_ + 0.4) * il, d_["y"] + 1.3 * il))
                if getattr(e_, "ferm_src", None) and e_.src_bbox:
                    fx_ = e_.src_bbox[0] + e_.src_bbox[2] / 2.0 + e_.ferm_src[0]
                    fy_ = e_.src_bbox[1] + e_.src_bbox[3] / 2.0 + e_.ferm_src[1]
                    _cov.append((fx_ - 1.6 * il, fy_ - 1.0 * il, fx_ + 1.6 * il, fy_ + 1.0 * il))
        _chb = [c_ for c_ in _chb if c_[0] and c_[0][0] in "ABCDEFG"]
        _wd, _cd, _sy = _co.find_words(
            _gw, score, _sg, _od.find_tesseract(), _cov, _chb,
            ds_boxes=[(i_["x0"], i_["y"] - i_["h"] / 2.0, i_["x1"], i_["y"] + i_["h"] / 2.0) for i_ in header_items
                      if "D.S" in (i_.get("text") or "") and i_.get("h")])
        if _cd:
            _rest, _nc = attach_pdf_chords(score, _cd, _sg, il)
            header_items += [dict(r_) for r_ in _rest]                              # [v10.30] 붙일 음이 없는 코드도 글자로는 남긴다
            if _nc:
                notes.append(f"그림에서 빠진 코드 이름 {_nc}개를 더 읽었습니다: " + ", ".join(c_["text"] for c_ in _cd[:8]))
        if _wd:
            header_items += [dict(w_) for w_ in _wd]
            notes.append("그림 글자 지시어를 읽었습니다: " + ", ".join(w_["text"] for w_ in _wd[:8]))
        from omr_bridge import source_shapes as _ssn
        for w_ in _ssn.find_nav_by_shape(_gw, score, _sg):                       # [v9.70]
            if not any(t_["x0"] < w_["x1"] and t_["x1"] > w_["x0"] and abs(t_["y"] - w_["y"]) < il for t_ in header_items):
                header_items.append(w_)
                notes.append(f"그림 글자 지시어를 모양으로 읽었습니다: {w_['text']}")
        from omr_bridge import rebuild as _rbr
        header_items += _rbr.rehearsal_letters(_gw, score, _sg, ctx.get("staff_left") or {},
                                               [i_ for i_ in header_items if i_.get("x1") is not None] + _harmony_items(score), il)       # [v10.05]
        _nav = _co.attach_nav(score, header_items, _sg, il)
        from omr_bridge import source_extras as _sxn
        _sy = _sxn.signs_from_pdf(ctx.get("pdf_glyphs"), _sg, _sy)                 # [v9.71]
        _cds = _co.find_codas(_gw, _sg)                                            # [v10.20]
        _sy = [s_ for s_ in _sy if s_["kind"] != "coda" or not any(abs(s_["x"] - c_["x"]) < 1.5 * il and abs(s_["y"] - c_["y"]) < 1.5 * il for c_ in _cds)] + _cds
        for s_ in _sy:
            ms_ = [m_ for m_ in score.measures if m_.system == s_["line"] and getattr(m_, "_src_bounds", None)]
            m_ = next((q_ for q_ in ms_ if q_._src_bounds[0] - 1.5 * il <= s_["x"] < q_._src_bounds[1] - 1.5 * il), None) \
                or (ms_[0] if ms_ else None)
            # 글자('To Coda'·'Coda') 옆의 그림은 같은 뜻 — 기호는 그리되 이동 뜻은 글자를 따른다
            if m_ is not None and not any(n_["kind"] == s_["kind"] and not n_.get("text_drawn")
                                          and abs(n_["x"] - s_["x"]) < (0.5 if s_.get("exact") else 2) * il and (not s_.get("exact") or abs(n_["y"] - s_["y"]) < 0.5 * il)
                                          for n_ in (getattr(m_, "nav", None) or [])):
                near_to = (s_["kind"] == "coda" and any(k_ == "to_coda" and abs(n_ - m_.number) <= 1 for n_, k_ in _nav)) \
                    or (s_["kind"] == "segno" and any(k_.startswith("ds") and abs(n_ - m_.number) <= 1 for n_, k_ in _nav))
                near_to = near_to or any(n_["kind"] == s_["kind"] and not n_.get("symbol_only") for n_ in (getattr(m_, "nav", None) or []))    # 겹세뇨의 둘째부터는 그림만
                m_.nav = list(getattr(m_, "nav", None) or []) + [
                    {"kind": s_["kind"], "x": s_["x"], "y": s_["y"], "h": s_["h"], "symbol_only": near_to,
                     **({"poly": s_["poly"], "holes": s_.get("holes")} if s_.get("poly") else {})}]
                _nav.append((m_.number, s_["kind"]))
        if _nav:
            notes.append("이동 기호를 마디에 등록했습니다(재생 순서·MusicXML에 쓰임): "
                         + ", ".join(f"{n_}마디 {_co.NAV_TEXT.get(k_, k_)}" for n_, k_ in _nav[:8]))
        ik.mark_text_blobs(getattr(score, "ink_blobs", None) or [], _wd + _cd, None) if (_wd or _cd) else None
    except Exception:
        import traceback
        traceback.print_exc()
    if ctx.get("lyric_tokens"):
        score_model.attach_lyrics(score, ctx["lyric_tokens"], il)
    staves = ctx["staves"]
    ch, cw = ctx["image_clean"].shape[:2]
    oh, ow = img.shape[:2]
    try:                                               # [v4.50] 꼬리 곡선 — 중간 단계(되돌리기 시험)가 되살린 것까지 마지막에
        from omr_bridge import ink_check as _ikf
        _ikf.drop_flag_arcs(score, ctx.get("staff_groups") or {})
        _gf = _ikf._gray(img, ctx.get("_upscale_factor") or 1.0)
        _ikf.drop_inkless_arcs(score, _gf, ctx.get("staff_groups") or {})             # [v9.50]
        from omr_bridge import source_extras as _sxf
        _ntr = _sxf.drop_ties_over_rests(score, _gf, ctx.get("staff_groups") or {})    # [v9.74]
        if _ntr:
            notes.append("쉼표를 건너뛴 붙임줄(원본에 없음)을 지웠습니다: " + ", ".join(f"{q_}마디" for q_ in _ntr))
        _ikf.mark_printed_rests(score, _gf)                                            # [v9.50]
        _ikf.link_grace_beams(score, _gf, ctx.get("staff_groups") or {})              # [v9.50]
        from omr_bridge import grace_ink as _gin2, finetune as _ftp
        _ftp.drop_pale_heads(score, _gf)                                               # [v10.02]
        _gin2.sync(score, _gf, ctx.get("staff_groups") or {}, singles=True)                          # [v10.02]
        _n_sa = _ikf.drop_staffline_arcs(score, _ikf._gray(img, ctx.get("_upscale_factor") or 1.0),
                                         ctx.get("staff_groups") or {})               # [v4.53]
        if _n_sa:
            notes.append(f"오선 줄 토막을 이음줄로 잘못 읽은 {_n_sa}곳을 지웠습니다")
        notes += _ikf.fix_slurs_from_omr(score, ctx.get("_omr_path"), ctx.get("staff_groups") or {},
                                         getattr(score, "_omr_sheet", 1))               # [v5.00]
        from omr_bridge import source_extras as _sxf
        _sxf.split_bridged_arcs(score, _gf, ctx.get("staff_groups") or {})             # [v9.60] 위 단계가 되살린 것까지
        from omr_bridge import source_shapes as _ssf
        _nst = _sxf.split_slur_into_ties(score, _gf, ctx.get("staff_groups") or {})    # [v9.72]
        if _nst:
            notes.append("이어 읽은 붙임줄을 하나씩 나누었습니다: " + ", ".join(f"{q_}마디" for q_ in _nst))
        _sxf.mark_stemless(score, _gf, ctx.get("staff_groups") or {})                  # [v9.72]
        from omr_bridge import finetune as _ft5
        _ft5.drop_arc_waves(score, ctx.get("staff_groups") or {})                      # [v10.03]
        _nhw = _sxf.find_hooked_waves(score, _gf, ctx.get("staff_groups") or {})       # [v9.72]
        if _nhw:
            notes.append("감고 시작하는 요성(물결선)을 원본 모양대로 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nhw))
        _nfs = _sxf.find_fall_strokes(score, _gf, ctx.get("staff_groups") or {})       # [v9.72]
        if _nfs:
            notes.append("음 뒤에 내리는 획(퇴성)을 원본 모양대로 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nfs))
        _ikf.measure_tuplet_pos(score, _gf, ctx.get("staff_groups") or {}, missing=True)   # [v9.71] 그 뒤에 정해진 셋잇단
        _sxf.place_uncurved_ties(score, _gf, ctx.get("staff_groups") or {})            # [v9.71]
        _sxf.extend_cut_arcs(score, _gf, ctx.get("staff_groups") or {})                # [v9.71]
        _ssf.refit_arcs(score, _gf, ctx.get("staff_groups") or {})                     # [v9.70]
        _sxf.retrace_tails(score, _gf)                                                 # [v9.71]
        _sxf.separate_nested_slurs(score, _gf, ctx.get("staff_groups") or {})          # [v9.73]
        _nhp, _ = _sxf.find_ink_hairpins(score, _gf, ctx.get("staff_groups") or {})    # [v9.98]
        if _nhp:
            notes.append("놓친 셈여림 쐐기(< >)를 원본에서 찾아 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nhp))
        _ngm = _sxf.find_gugak_marks(score, _gf, ctx.get("staff_groups") or {})        # [v9.73]
        if _ngm:
            notes.append("국악 표시(내리는 획·괄호 표시·짧은 쐐기)를 원본 모양대로 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _ngm))
        _sxf.find_left_halves(score, _gf, ctx.get("staff_groups") or {})               # [v9.71]
        _nws = _sxf.drop_word_sigimsae(score, ctx.get("staff_groups") or {})           # [v9.73]
        if _nws:
            notes.append("가사 글자를 물결선으로 읽은 것을 지웠습니다: " + ", ".join(f"{q_}마디" for q_ in _nws))
        _nsc = _sxf.find_scoops(score, _gf, ctx.get("staff_groups") or {})             # [v9.72]
        if _nsc:
            notes.append("음 앞에서 감아 들어오는 짧은 호를 원본 모양대로 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _nsc))
        notes += _ikf.tidy_around_added_notes(score, ctx.get("staff_groups") or {}, score.ink_blobs)   # [v4.81]
        _n_ts = _ikf.drop_tiny_slurs(score, ctx.get("_omr_path"), ctx.get("staff_groups") or {},
                                     getattr(score, "_omr_sheet", 1))                 # [v4.54]
        if _n_ts:
            notes.append(f"작은 조각을 이음줄로 잘못 읽은 {_n_ts}곳을 지웠습니다")
        _n_ch = _ikf.drop_arcs_on_chord_names(score, ctx.get("_omr_path"), ctx.get("staff_groups") or {},
                                              getattr(score, "_omr_sheet", 1))          # [v7.21]
        if _n_ch:
            notes.append(f"코드 이름 글자를 이음줄로 잘못 읽은 {_n_ch}곳을 지웠습니다")
    except Exception:
        pass
    try:                                                   # [v5.00] 한 줄 타악기 오선·장구 네모 칸
        from omr_bridge import gugak as _gk
        notes += _gk.attach(score, img, ctx, ctx.get("_upscale_factor") or 1.0)
    except Exception:
        pass
    try:
        from omr_bridge import ink_check as _ik3
        _ik3.refresh_unexplained(score)                        # [v7.41] 끝에 한 번 더(마지막 되살리기 뒤)
    except Exception:
        pass
    try:                                                       # [v6.10] 원본 선 굵기·오선 진하기
        from score import engrave as _eng
        from omr_bridge import ink_check as _ik2
        score.engrave = _eng.measure(_ik2._gray(img, ctx.get("_upscale_factor") or 1.0), ctx)
        _cw = _eng.chord_weight(_ik2._gray(img, ctx.get("_upscale_factor") or 1.0), score, ctx)
        if _cw:
            score.engrave["chord_weight"] = _cw                       # [v7.43] 코드 글자 굵기(원본)
        if ctx.get("hangul_font"):
            score.engrave["lyric_font"] = ctx["hangul_font"]          # [v6.14] 가사 글꼴 갈래(명조·고딕)
        elif _ai and _ai.get("lyric_font"):
            score.engrave["lyric_font"] = _ai["lyric_font"]           # [v6.60] 그림 악보는 AI가 본 글꼴 갈래
    except Exception:
        pass
    pm = PageModel(
        score=score, notes=notes, header_items=header_items,
        title_credits=ctx.get("title_credits") or {},
        barlines=barlines, barline_types=barline_types,
        by_sys=[staves[i * 5:(i + 1) * 5] for i in range(len(staves) // 5)],
        staff_groups=dict(ctx.get("staff_groups") or {}),
        staff_left=dict(ctx.get("staff_left") or {}),
        staff_clefs=dict(ctx.get("staff_clefs") or {}),
        staff_parts=dict(ctx.get("staff_parts") or {}),
        sx=ow / cw, sy=oh / ch, warnings=list(doc.warnings or []))
    try:
        from omr_bridge import source_extras as _sxl
        from omr_bridge import ink_check as _ikl
        _gl = _ikl._gray(img, ctx.get("_upscale_factor") or 1.0)
        _pbq = _sxl.pair_beamed_quarter(score, _gl, pm.staff_groups)                 # [v9.98]
        if _pbq:
            pm.notes.append("빔으로 이어진 8분음표 둘을 4분음표 하나로 읽은 것을 바로잡았습니다: " + ", ".join(f"{q_}마디" for q_ in _pbq))
        _sxl.reorder_added(score)                                                   # [v9.98]
        _slb = _sxl.settle_leading_bars(score, pm.barlines, pm.barline_types)       # [v9.98]
        _sxl.tidy_groups(score, _gl, pm.staff_groups)
        from omr_bridge import finetune as _ft
        pm.notes += _ft.run(score, _gl, pm.staff_groups)                            # [v10.0]
        if _slb:
            pm.notes.append("줄 맨 앞 도돌이표를 제자리에 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _slb))
    except Exception:
        import traceback
        traceback.print_exc()
    try:                                                       # [v9.98] 겹쳐 보고 남은 선을 고친다
        from omr_bridge import selfcheck as _sc, rebuild as _rbk
        _fk = _rbk.drop_false_keys(score, pm.staff_groups, ctx.get("glyphs"))                              # [v10.05]
        if _fk:
            pm.notes.append("임시표를 새 조표로 읽은 것을 지웠습니다: " + ", ".join(f"{q_}마디" for q_ in _fk))
        _ta = _rbk.touched_accidentals(score, _gl, pm.staff_groups)                      # [v10.06]
        if _ta:
            pm.notes.append("다른 기호에 닿아 있던 임시표를 넣었습니다: " + ", ".join(f"{q_}마디" for q_ in _ta))
        score._glyphs = ctx.get("glyphs") or None                                        # [v10.10]
        score._vectors = ctx.get("vectors") or None                                      # [v11.0]
        if score._vectors:
            _page_meter(score, carry_time)
            _exact(score, pm.staff_groups, fresh=True, notes=pm.notes, carry=carry_time)
        from omr_bridge import exact_reader as _xr
        _xr.lock(score)                                                                  # [v11.20]
        from omr_bridge import pdf_vectors as _pvc
        from omr_bridge import glyph_sync as _gs
        from omr_bridge import glyph_fill as _gf                                          # [v10.60]
        for fn, msg in ((lambda: _gf.shared_flags(score, _gl, score._glyphs, pm.staff_groups), "한 머리를 두 성부가 함께 쓰는 자리의 빠진 음을 넣었습니다"),
                        (lambda: _gf.missing_rests(score, score._glyphs, pm.staff_groups), "원본에 찍힌 쉼표를 넣었습니다")):
            _q = fn()
            if _q:
                pm.notes.append(msg + ": " + ", ".join(f"{v}마디" for v in _q))
        _gs.brackets(score, _gl, pm.staff_groups)
        from omr_bridge import pdf_vectors as _pvb
        _pvb.bare_brackets(score, score._glyphs, pm.staff_groups)                                  # [v11.30]
        _pvb.bar_styles(score, pm.staff_groups, pm.staff_parts)
        _gs.c_heads(score, score._glyphs or [], pm.staff_groups, ctx.get("staff_clefs"), pm.staff_clefs)        # [v11.30] 소프라노·테너 음자리표
        pm.notes += _gs.run(score, _gl, score._glyphs, pm.staff_groups, ctx.get("staff_clefs") or {})
        if not any(g["key"].startswith("clef") for g in score._glyphs or []):             # [v10.90] 그림뿐인 악보의 작은 음자리표
            from omr_bridge import ink_clefs as _icl
            _ic = _icl.run(score, _gl, pm.staff_groups, pm.staff_left, ctx.get("staff_clefs") or {})
            if _ic:
                pm.notes.append("마디 가운데의 음자리표를 원본 모양으로 찾아 넣었습니다: " + ", ".join(f"{v}마디" for v in _ic))
        _mk = _gs.move_tail_keys(score, pm.staff_groups)
        if _mk:
            pm.notes.append("줄 끝의 예고 조표를 다음 줄부터 바뀌는 것으로 바로잡았습니다: " + ", ".join(f"{v}마디" for v in _mk))
        _gf.key_positions(score, score._glyphs, pm.staff_groups)
        from omr_bridge import glyph_symbols as _gsy                                      # [v11.0] 표준 번호가 붙은 글꼴의 셈여림·페달·주법
        pm.notes += _gsy.run(score, score._glyphs, pm.staff_groups)
        _gf.ghost_fermatas(score, _gl, pm.staff_groups)
        if _gs.tuplets_from_digits(score, score._glyphs or [], pm.staff_groups):
            pm.notes.append("잇단음을 원본의 숫자로 찾았습니다")
        _gs.drop_inner_voltas(score, pm.staff_groups)                                     # [v10.90]
        from omr_bridge import implicit as _imp                                           # [v10.90]
        _imp.settle_capacity(score)
        _gs.split_beams(score, _gl, pm.staff_groups)
        from omr_bridge import cross_beam as _xb
        _xq = _xb.run(score, _gl, pm.staff_groups)
        if _xq:
            pm.notes.append("두 보표에 걸친 빔을 원본대로 이었습니다: " + ", ".join(f"{v}마디" for v in _xq))
        _it = _imp.implicit_triplets(score)
        if _it:
            pm.notes.append("숫자를 생략한 셋잇단음표로 읽었습니다: " + ", ".join(f"{v}마디" for v in _it))
        if _gs.bar_rests(score, _gl, pm.staff_groups, pm.barlines):
            pm.notes.append("여러 마디 쉼표를 원본에서 찾아 넣었습니다")
        if (_pvc.sync_ottavas(score, pm.staff_groups) if score._vectors else None) or _gs.ottava_lines(score, _gl, pm.staff_groups):
            pm.notes.append("옥타브 표시(8va)를 원본에서 찾아 넣었습니다")
        from omr_bridge import arc_follow as _af                                          # [v10.90]
        _af.run(score, _gl, pm.staff_groups)
        _af.drop_accents_on_arcs(score, _gl, pm.staff_groups)
        seal_recognized(score)
        if _pvc.run(score, pm.staff_groups):
            pm.notes.append("이음줄과 쐐기를 PDF의 도형에서 정확히 읽었습니다")
        _xr.restore(score)
        pm.notes += _sc.run(pm, doc.stacked_bgr, _gl)
        _xr.restore(score)
        _ts = _gs.chord_tie_strands(score, _gl, pm.staff_groups)
        if _ts:
            pm.notes.append("화음 붙임줄의 빠진 가닥을 원본에서 찾아 넣었습니다: " + ", ".join(f"{v}마디" for v in _ts))
        _st = _gf.short_ties(score, _gl, pm.staff_groups)
        if _st:
            pm.notes.append("바짝 붙은 두 음 사이의 붙임줄을 원본에서 찾아 넣었습니다: " + ", ".join(f"{v}마디" for v in _st))
        _gs.arpeggios(score, _gl, [g for g in score._glyphs or [] if g["key"] == "wiggle"], pm.staff_groups)      # [v10.60] 다시 읽어 넣은 화음의 물결
        _gs.anchor_ottavas(score, pm.staff_groups)
        _gs.split_beams(score, _gl, pm.staff_groups)
        _xb.run(score, _gl, pm.staff_groups)
        _gs.beam_breaks(score, _gl, pm.staff_groups)
        _af.run(score, _gl, pm.staff_groups)
        _af.drop_accents_on_arcs(score, _gl, pm.staff_groups)
        _gs.volta_labels(score, _gl)
        _pvc.run(score, pm.staff_groups)
        _gsy.run(score, score._glyphs, pm.staff_groups)                                  # 자기 점검이 옮기거나 지운 것을 다시 맞춘다
        _imp.implicit_triplets(score)
        if getattr(score, "_glyphs", None):
            _gs.column_dots(score, _gl, score._glyphs, pm.staff_groups)
            _gs.tuplets_from_digits(score, score._glyphs, pm.staff_groups)
            _gs.place_digits(score, _gl, score._glyphs, pm.staff_groups)
        _xr.restore(score)
        if score._vectors:
            _xr.repitch(score)
        seal_recognized(score)
        _ft.flag_widths(pm.score, _gl, pm.staff_groups)                                  # [v10.04] 이음줄을 다 맞춘 뒤에(꼬리에 걸친 짧은 붙임줄 — 잠보 13마디)
    except Exception:
        import traceback
        traceback.print_exc()
    try:                                                       # [v10.0] 글자(코드 D 등)를 셈여림으로 넣은 것
        from omr_bridge import source_extras as _sxd
        _ld = _sxd.letter_dynamics(score, pm.header_items)
        for _m, _e in _ld:
            _e.dynamic = None
    except Exception:
        import traceback
        traceback.print_exc()
    return pm



def _page_meter(score, carry_time):
    """[v11.0] 박자표가 한 글자도 찍히지 않은 쪽은 앞쪽 끝의 박자를 그대로 잇는다. Audiveris는 이런 쪽에서 음 길이를 보고 박자를
    짐작해 넣는다(With still increasing blessings: 4/2인데 2쪽부터 2/2 → 마디를 넘는다고 음을 버렸다)."""
    if not carry_time or not carry_time[0] or not carry_time[1]:
        return
    if any(g["key"].startswith("ts") or g.get("code") in range(0xE080, 0xE0A0) for g in score._glyphs or []):
        return
    score.beats, score.beat_type, score.time_sig_known, score.ts_header_inferred = int(carry_time[0]), int(carry_time[1]), True, True
    for m in score.measures:
        m.time_sig_change = m.ts_printed = None


def _exact(score, groups, fresh=False, notes=None, carry=None):
    """[v11.0] 음표를 PDF의 글꼴·도형에서 직접 읽어 넣는다. fresh면 다시 읽는다"""
    try:
        from omr_bridge import exact_reader as xr
        if fresh or getattr(score, "_exact", None) is None:
            xr.meters(score, groups, carry)
            xr.read(score, groups)
        xr.keys(score, groups)
        got = xr.apply(score, groups)
        if got and notes is not None:
            notes.append(f"음표를 그림이 아니라 PDF에 든 글꼴과 도형에서 직접 읽었습니다: {len(got)}마디")
        return got
    except Exception:
        import traceback
        traceback.print_exc()
        return []


def apply_pdf_time_signatures(score, sigs, staff_groups, barlines, il):
    """[v3.80] PDF 글자 층에서 읽은 박자표(원본 그 자체)를 마디에 넣는다.
      · 박자표 자리의 마디(그 줄에서 박자표보다 오른쪽에 요소가 있는 첫 마디)에 둔다.
      · 그 자리에 겹친 음표는 박자표 숫자를 음표로 잘못 읽은 것 → 지운다(성가 324번: 4/8을 2분음표 화음으로).
      · 곡 첫 마디면 곡 박자, 앞과 값이 다르면 박자 바뀜, 같으면 다시 찍은 것(ts_printed만).
    반환: 알림용 문구 목록(넣은 것이 없으면 빈 목록)."""
    if not sigs or not score.measures:
        return []
    placed, ts_symbols = {}, {}
    for sg in sigs:
        cy = (sg["y0"] + sg["y1"]) / 2.0
        line = None
        for ln, grp in staff_groups.items():
            for k, ys in enumerate(grp):
                if ys[0] - 0.5 * il <= cy <= ys[-1] + 0.5 * il:
                    line = (ln, k + 1)
        if line is None:
            continue
        ln, sn = line
        ms = sorted((m for m in score.measures if m.system == ln), key=lambda m: m.number)
        bars = sorted(barlines.get(ln, []) or [])
        target = None
        # [v4.00] 박자표보다 오른쪽에 요소가 있는 첫 마디(세로줄 번호로 세면 겹세로줄에서 한 마디 밀렸다 — 성가 71번 24마디)
        for m in ms:
            if any(e.src_bbox and e.src_bbox[0] + e.src_bbox[2] / 2.0 >= sg["x0"] - 0.4 * il for e in m.elements):
                target = m
                break
        if target is None:
            for i, m in enumerate(ms):
                right = bars[i] if i < len(bars) else 1e12       # 이 마디의 오른쪽 세로줄
                if right > sg["x1"]:
                    target = m
                    break
        if target is None:
            continue
        # 박자표 숫자를 음표로 읽은 것 지우기(그 보표, 박자표 폭 안)
        before = len(target.elements)
        target.elements[:] = [e for e in target.elements
                              if not (e.kind == "note" and e.src_bbox and e.staff_no == sn
                                      and sg["x0"] - 0.4 * il <= e.src_bbox[0] + e.src_bbox[2] / 2.0 <= sg["x1"] + 0.4 * il)]
        placed.setdefault(target.number, (target, sg["beats"], sg["beat_type"], before - len(target.elements)))
        if sg.get("symbol"):
            ts_symbols[target.number] = sg["symbol"]
        target.ts_src_x = (sg["x0"] + sg["x1"]) / 2.0          # [v4.00] 원본에서 박자표가 찍힌 자리(가운데 x)
        # [v4.00] Audiveris가 같은 박자표를 한 마디 앞(세로줄 앞)에 붙여 둔 것은 지운다
        for pm in score.measures:
            if pm.number == target.number - 1 and getattr(pm, "time_sig_change", None) \
                    and tuple(pm.time_sig_change)[:2] == (sg["beats"], sg["beat_type"]):
                pm.time_sig_change = None
                pm.ts_printed = None
    if not placed:
        return []
    ms_all = sorted(score.measures, key=lambda m: m.number)
    out = []
    # 곡 박자: 첫 마디에 있으면 그것, 없으면 인식된 것을 유지
    first = ms_all[0]
    cur = (score.beats, score.beat_type) if getattr(score, "time_sig_known", True) else None
    for m in ms_all:
        if m.number in placed:
            _m, b, bt, removed = placed[m.number]
            m.ts_printed = (b, bt, ts_symbols.get(m.number))
            if m is first:
                score.beats, score.beat_type, score.time_sig_known = b, bt, True
                score.ts_symbol = ts_symbols.get(m.number)
                m.time_sig_change = None
            else:
                m.time_sig_change = (b, bt) if cur != (b, bt) else None
                if cur is None:                          # 첫 마디 박자를 몰랐다 → 이 박자표가 처음
                    m.time_sig_change = (b, bt)
            cur = (b, bt)
            out.append(f"{m.number}마디 {b}/{bt}" + (f"(숫자를 음표로 읽은 {removed}개 지움)" if removed else ""))
        elif getattr(m, "time_sig_change", None):
            if tuple(m.time_sig_change) == cur:
                m.time_sig_change = None
            else:
                cur = tuple(m.time_sig_change)
        m.target_capacity = None if m.number >= min(placed) else m.target_capacity
    return out


def seal_recognized(score):
    """[v10.50] 인식하는 동안 우리가 길이·음높이를 바로잡은 음은 '사용자가 고친 음'이 아니다. _orig을 지금 값으로 맞춰 원본에서 잰
    곡선·빔·기둥을 그대로 쓰게 한다. 고치는 곳마다 따로 맞추다가 빠뜨린 곳이 있었다(가시 9마디: 붙임줄이 관례 자리에 그려짐)."""
    for m in score.measures:
        for e in m.elements:
            if getattr(e, "_orig", None) is not None:
                e._orig = (e.step, e.octave, e.duration_base, e.src_x)


def drop_tail_measures(score, ctx):
    """겹세로줄 뒤에 예고 박자표·조표만 찍힌 줄 끝을 마디로 센 것(오선 끝을 쉼표로 읽어 생긴다): 음표가 없고 진짜 쉼표도 없는 좁은 마지막 마디를
    없애고, 그 박자·조 바뀜은 다음 줄 첫 마디로 넘긴다. 반환: 없앤 마디 번호들."""
    tails, out = getattr(score, "staff_tail", None) or {}, []
    for sid, grp in sorted((ctx.get("staff_groups") or {}).items()):
        ms = sorted((m for m in score.measures if m.system == sid), key=lambda q: q.number)
        if len(ms) < 2 or not grp:
            continue
        m, b, il = ms[-1], getattr(ms[-1], "_src_bounds", None), (grp[0][4] - grp[0][0]) / 4.0
        nx = next((q for q in score.measures if q.number == m.number + 1), None)
        gl = ctx.get("glyphs") or []
        # [v11.20] 박자가 바뀐 것을 아직 모르는 때도 있다(Le Rêve 13마디 뒤 12/8): 줄 끝에 박자표 글자가 있으면 예고다
        cue = b and any((g["key"].startswith("ts") or 0xE080 <= (g.get("code") or 0) <= 0xE08B) and g["x0"] > b[0] - 0.3 * il
                        and grp[0][0] - il < (g["y0"] + g["y1"]) / 2.0 < grp[-1][4] + il for g in gl)
        if nx is None or not b or not (cue or any(q.time_sig_change or getattr(q, "key_change", None) is not None for q in (m, nx))) or not m.elements:
            continue
        # [v10.50] 예고 조표의 ♮·♯을 2분음표로 읽은 것도(귀로 5마디): 글꼴로 읽은 쪽인데 그 자리에 머리는 없고 조표 글자가 있다
        at = lambda e, ks: any(g["key"] in ks and g["x0"] - 0.6 * il < e.src_bbox[0] + e.src_bbox[2] / 2.0 < g["x1"] + 0.6 * il
                               and g["y0"] - 0.6 * il < e.src_bbox[1] + e.src_bbox[3] / 2.0 < g["y1"] + 0.6 * il for g in gl)
        fake = lambda e: bool(gl and e.src_bbox and e.kind == "note" and at(e, ("sharp", "flat", "natural")) and not at(e, ("head", "half", "whole", "xhead")))
        if any(not fake(e) and (e.kind != "rest" or not e.src_bbox or e.src_bbox[2] > 0.45 * il) for e in m.elements):
            continue
        gone = {id(e) for e in m.elements}
        xs = [e.src_bbox[0] + e.src_bbox[2] for e in m.elements if e.src_bbox]
        end = tails.get(sid) or (max(xs) if xs else None)
        if end is None or end - b[0] > 6.0 * il:
            continue
        nx.time_sig_change = nx.time_sig_change or m.time_sig_change
        for k in ("ts_symbol", "ts_printed"):
            if getattr(m, k, None) is not None and getattr(nx, k, None) is None:
                setattr(nx, k, getattr(m, k))
        if getattr(m, "key_change", None) is not None and getattr(nx, "key_change", None) is None:
            nx.key_change = m.key_change
        score.measures.remove(m)
        score.arcs[:] = [a for a in score.arcs if id(a.start) not in gone and id(a.stop) not in gone]
        for q in score.measures:
            if q.number > m.number:
                q.number -= 1
        score.staff_tail = {**tails, sid: float(end)}
        tails = score.staff_tail
        out.append(m.number)
    return out


def place_measure_numbers(score, text_items, staff_groups, staff_left, il, sheet=1):
    """[v9.60] 원본에 찍힌 줄 머리 마디 번호(중경고 교가·봄이 오면)를 원본 자리에 그린다. 숫자뿐인 글자 가운데 줄 머리 근처(보표 시작선
    ±2.5칸), 첫 보표 위 0.8~4.5칸에 있는 것만 남기고 나머지 숫자는 전처럼 버린다. 줄 첫 마디에 src_num으로도 적어, 편집기가 따로
    붙이던 번호와 겹치지 않게 한다."""
    first = {}
    for m in sorted(score.measures, key=lambda q: q.number):
        first.setdefault(m.system, m)
    # [v10.30] 둘째 쪽부터는 쪽 안의 마디 번호가 1부터라 찍힌 번호와 크게 다르다(다행이다) — 줄마다의 차이가 한결같으면 그 차이를 쪽의 시작 번호로 본다
    keep, last, cand = [], 0, []
    for it in sorted(text_items, key=lambda q: q.get("y") or 0):
        if not it.get("mnum"):
            keep.append(it)
            continue
        for sid, grp in staff_groups.items():
            m = first.get(sid)
            if not grp or m is None or getattr(m, "src_num", None):
                continue
            if 0.8 * il <= grp[0][0] - it["y"] <= 4.5 * il and abs(it["x0"] - (staff_left.get(sid) or 0)) <= 2.5 * il:
                cand.append((it, m, int(it["text"])))
                break
    off = 0
    d = sorted(v - m.number for _i, m, v in cand)
    if len(d) >= 2 and d[len(d) // 2] > 4:
        mid = d[len(d) // 2]
        if sum(abs(q - mid) <= 4 for q in d) >= max(2, 0.7 * len(d)):
            off = mid
    if len(cand) == 1 and sheet > 1 and cand[0][1].number == 1 and cand[0][2] > 4 * (sheet - 1):      # 한 줄뿐인 끝 쪽(사랑해도 될까요 5쪽)
        off = cand[0][2] - 1
    for it, m, v in cand:
        if getattr(m, "src_num", None) or (m.number == 1 and off == 0):
            continue
        if last < v and abs(v - off - m.number) <= max(4, m.number // 4):
            m.src_num, last = it["text"], v
            keep.append(it)
    return keep


def absorb_volta_numbers(score, text_items, staff_groups, il):
    """[v6.72] PDF 글자 '1.'·'2.'(볼타 꺾쇠 안 번호)를 볼타 번호로 쓰고 글자에서는 뺀다 — 그대로 두면 편집 악보가 그리는
    볼타 번호와 겹쳐 찍혔고, Audiveris가 두 볼타를 다 '1'로 읽은 곡은 번호까지 틀렸다(성가 429번 4·6마디)."""
    import re as _re
    num_re = _re.compile(r"^\s*(\d)\s*\.?(\s*,?\s*\d\s*\.?)*\s*$")
    ms = sorted(score.measures, key=lambda q: q.number)
    keep = []
    if any(m.ending for m in ms):                          # [v9.50] '1.C'처럼 번호와 코드가 붙어 읽힌 것을 나눈다(성가 259번 9마디)
        from score import chords as _chv
        sp_ = []
        for it in text_items:
            q_ = _re.match(r"^\s*((?:\d\.\s*)+)([A-G]\S*)\s*$", it.get("text") or "")
            if q_ and _chv.is_chord_text(q_.group(2)) and it.get("x0") is not None and it.get("x1") is not None:
                n1, n2 = len(q_.group(1).strip()) * 0.42, 0.3 + 0.7 * len(q_.group(2))
                cut = it["x0"] + (it["x1"] - it["x0"]) * n1 / (n1 + n2)
                sp_ += [dict(it, text=q_.group(1).strip(), x1=cut), dict(it, text=q_.group(2), x0=cut)]
            else:
                sp_.append(it)
        text_items = sp_
    for it in text_items:
        t = (it.get("text") or "")
        mt = num_re.match(t)
        if not mt or not any(m.ending for m in ms):
            keep.append(it)
            continue
        cy = it.get("y", 0)
        x0 = it.get("x0", 0)
        hit = None
        for line, grp in staff_groups.items():
            if not grp or not (0.0 <= grp[0][0] - cy <= 6.0 * il):
                continue
            for i, m in enumerate(ms):
                b = getattr(m, "_src_bounds", None)
                if m.system != line or not m.ending or not b:
                    continue
                if abs(b[0] - x0) <= 3.0 * il:
                    hit = i
                    break
            if hit is not None:
                break
        if hit is None:
            keep.append(it)
            continue
        new = int(mt.group(1))
        old = ms[hit].ending
        h_, y_ = it.get("h", il), cy
        if h_ > 1.6 * il:                                 # 더 큰 코드 글자와 한 줄로 묶여 잰 높이(성가 429번 '2. Fm') → 윗선 기준으로
            y_, h_ = cy - h_ / 2.0 + 0.5 * il, 1.3 * il
        ms[hit].ending_src = {"text": t.strip(), "x0": x0, "x1": it.get("x1", x0), "y": y_, "h": h_}   # [v9.44]
        j = hit
        while j < len(ms) and ms[j].ending == old:
            ms[j].ending = new
            if ms[j].end_barline in ("repeat_end", "final", "double"):
                break
            j += 1
    return keep


def _harmony_items(score):
    """음에 붙은 코드 이름의 자리들(글자 항목 꼴)."""
    out = []
    for m in score.measures:
        for e in m.elements:
            for h in (getattr(e, "harmony", None), getattr(e, "harmony2", None)):
                if h and h.get("x") is not None and h.get("y") is not None:
                    w = (h.get("bw") or 20.0) / 2.0
                    out.append({"x0": h["x"] - w, "x1": h["x"] + w, "y": h["y"]})
    return out


def attach_pdf_chords(score, text_items, staff_groups, il):
    """[v3.00] PDF 글자(원본 자리) 중 코드 이름을 그 아래 보표의 가장 가까운 음에 붙인다.
    조건: 코드 문법(근음 대문자) + 어떤 보표 맨 윗줄보다 0.3~6칸 위. 반환: (남은 글자들, 붙인 수)."""
    from score import chords as _ch
    import re as _re
    from omr_bridge import finetune as _ft7
    text_items = _ft7.drop_ai_doubles(text_items, il)                                  # [v10.04]
    # [v3.71] "A7 D D.C."처럼 코드 이름과 이동 기호(D.C.·Fine…)가 한 줄로 붙어 읽힌 글자는 낱말로 쪼갠다
    # (통째로는 코드 문법이 아니라서 코드가 글자로만 남고 코드 이름 기능(조옮김·반주)에서 빠졌다)
    nav_re = _re.compile(r"^(d\.?c\.?|d\.?s\.?|fine|coda|al|to|segno)$", _re.I)
    # [v6.72] 볼타 번호('2.')·괄호 낱말('(독창)')이 코드와 한 줄로 붙은 것도 쪼갠다(성가 429: '2. Fm', '(독창) Bb7')
    side_re = _re.compile(r"^(\d\.?|\([^()]*\))$")
    split_items = []
    for it in text_items:
        t = (it.get("text") or "").strip()
        toks = t.split()
        if len(toks) > 1 and any(tk[0].isupper() and _ch.is_chord_text(tk) and not nav_re.match(tk) for tk in toks) \
                and all((tk[0].isupper() and _ch.is_chord_text(tk)) or nav_re.match(tk) or side_re.match(tk)
                        for tk in toks):
            x0, x1 = it.get("x0", 0), it.get("x1", 0)
            per = (x1 - x0) / max(1, len(t))
            pos, groups = 0, []
            for tk in toks:
                i = t.index(tk, pos)
                pos = i + len(tk)
                is_nav = bool(nav_re.match(tk))
                if side_re.match(tk):
                    groups.append([i, pos, tk, False])
                    continue
                if is_nav and groups and groups[-1][3]:
                    groups[-1][1] = pos                       # 이어지는 이동 기호 낱말은 한 덩어리("D.S. al Fine")
                    groups[-1][2] += " " + tk
                else:
                    groups.append([i, pos, tk, is_nav])
            for i, j, txt, _nav in groups:
                q_ = [v for v in (it.get("cxs") or [])[i:j] if v] if len(it.get("cxs") or []) == len(t) else []
                # [v10.0] 글자마다 잰 자리로 나눈다 — 고르게 나누면 코드 옆 'D.C.'가 반 칸 밀리고 원본 글꼴도 잃었다(성가 40·94·225번)
                split_items.append(dict(it, text=txt, x0=min(v[0] for v in q_) if q_ else x0 + i * per,
                                        x1=max(v[1] for v in q_) if q_ else x0 + j * per, raw=txt if q_ else it.get("raw"), cxs=None))
                if q_:                                    # 높이도 제 글자의 것으로(코드와 D.C.의 높이가 다르다)
                    a_, b_ = min(v[2] for v in q_), max(v[3] for v in q_)
                    split_items[-1].update(y=(a_ + b_) / 2.0, h=max(v[3] - v[2] for v in q_))
        else:
            split_items.append(it)
    text_items = split_items
    keep, n = [], 0
    for it in text_items:
        t = (it.get("text") or "").strip()
        if not t or not t[0].isupper() or not _ch.is_chord_text(t) or nav_re.match(t):
            keep.append(it)
            continue
        cx = (it.get("x0", 0) + it.get("x1", 0)) / 2.0
        cy = it.get("y", 0)
        best = None
        for line, grp in staff_groups.items():
            for k, ys in enumerate(grp):
                gap = ys[0] - cy
                if 0.3 * il <= gap <= (9.8 if it.get("sure") else 6.0) * il and (best is None or gap < best[0]):
                    best = (gap, line, k + 1)
        if best is None:
            keep.append(it)
            continue
        _g, line, sn = best
        # [v6.72] 코드 글자(특히 'B♭'의 ♭)를 Audiveris가 보표 위 음표 머리로 읽은 것 — 글자 자리와 겹치고
        # 보표 맨 윗줄보다 1칸 넘게 위인 음은 지운다(성가 079번 5마디: D5 위에 B5 2분음표가 화음으로 붙음)
        top_y = staff_groups[line][sn - 1][0]
        for m_ in score.measures:
            if m_.system != line:
                continue
            for e_ in list(m_.elements):
                if e_.kind != "note" or e_.staff_no != sn or not e_.src_bbox or getattr(e_, "synthetic", False):
                    continue
                hx = e_.src_bbox[0] + e_.src_bbox[2] / 2.0
                hy = e_.src_bbox[1] + e_.src_bbox[3] / 2.0
                if it.get("x0", 0) - 0.3 * il <= hx <= it.get("x1", 0) + 0.3 * il and abs(hy - cy) <= 1.2 * il \
                        and hy < top_y - 1.0 * il:
                    m_.elements.remove(e_)
                    rest = [q for q in m_.elements if q.chord_group == e_.chord_group and e_.chord_group not in (None, -1)]
                    if len(rest) == 1:
                        rest[0].chord_group = -1
        cand = [e for m in score.measures if m.system == line for e in m.elements
                if e.staff_no == sn and e.src_bbox and not e.is_grace]
        if not cand:
            keep.append(it)
            continue
        def _dx(q, x_):
            return abs((q.src_bbox[0] + q.src_bbox[2] / 2.0) - x_)
        e = min(cand, key=lambda q: _dx(q, cx))
        h = _ch.parse(t)
        h.update({"x": cx, "y": cy, "src": it.get("src") or "pdf"})
        if it.get("sure"):
            h["sure"], h["_it"] = True, dict(it)
        if it.get("measured"):                                        # [v10.05] AI 글자지만 자리는 원본에서 확인했다
            h["measured"] = True
        if it.get("x0") is not None and it.get("x1") is not None:
            h["bw"] = float(it["x1"]) - float(it["x0"])               # [v7.43] 글자 굵기 재기용 너비·높이
        if it.get("h"):
            h["bh"] = float(it["h"])
        if it.get("face"):                                            # [v9.62] 원본 글꼴 갈래와 찍힌 글자 그대로(C#dim·Bb)
            h["face"], h["raw"], h["raw_of"] = it["face"], t, _ch.display(h)      # 코드를 고치면 raw는 쓰이지 않는다
        # [v10.30] 긴 음 하나 위의 셋째 코드부터(가수가 쉬는 마디에 코드 넷 — 넌 감동이었어)는 앞의 것을 덮어쓰지 않고 글자로 남긴다
        o1_, o2_ = getattr(e, "harmony", None), getattr(e, "harmony2", None)
        if o1_ and o2_ and all(o_.get("x") is not None and abs(o_["x"] - cx) > 1.5 * il for o_ in (o1_, o2_)):
            free = [q for q in cand if not getattr(q, "harmony", None) and _dx(q, cx) < 8 * il]
            if not free:
                keep.append(it)
                continue
            e = min(free, key=lambda q: _dx(q, cx))
        old = getattr(e, "harmony", None)
        if old and old.get("x") is not None and abs(old["x"] - cx) > 1.5 * il and abs((old.get("y") or cy) - cy) < 1.5 * il:
            # [v9.71] 긴 음 하나 위에 코드가 둘(성가 046번 16마디 D–G) — 먼저 붙은 코드를 덮어쓰지 않는다
            first, second = (old, h) if _dx(e, old["x"]) <= _dx(e, cx) else (h, old)
            e.harmony = first
            if second["x"] > first["x"]:                   # 음보다 왼쪽(음자리표·조표 위)의 것은 잘못 읽은 글자다(통일송 21마디)
                e.harmony2 = second
            elif second.get("_it"):                       # [v10.30] 모양까지 확인한 코드 이름은 버리지 않고 글자로 남긴다
                keep.append(dict(second["_it"]))
        else:
            e.harmony = h
        n += 1
    for m in score.measures:
        for e in m.elements:
            for h in (getattr(e, "harmony", None), getattr(e, "harmony2", None)):
                if h:
                    h.pop("_it", None)
    return keep, n
