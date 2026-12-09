# omr_bridge/free_meter.py
# ---------------------------------------------------------------------------
# [v6.30] 마디줄 없이 길게 이어지는 줄(가곡 초수대엽·편수대엽 같은 자유 박자 악보) 다시 읽기.
#   Audiveris는 음표 머리·기둥·빔·꼬리를 거의 다 찾고 길이까지 알아내지만, 한 마디에 30개 넘는 음이 이어지고
#   박자표까지 잘못 읽으면(초수대엽 '10' → 3/4, 확신도 0.26) 리듬 단계에서 박자 위치를 정하지 못하고
#   ("No timeOffset for HeadChordInter", "MeasureStack no correct rhythm") 그 음표를 MusicXML로 내보내지 않는다
#   (초수대엽: 찾은 음 62 + 쉼표 6 가운데 10개만 내보냄).
#   → 박자표를 지우고, 화음 사이 빈자리(빔이 걸치지 않은 곳)에 약 10칸마다 '가상 마디줄'을 그은 그림으로
#     한 번 더 인식한다. 짧은 마디는 박자 위치가 정해져 모두 내보내진다(초수대엽: 68개 전부).
#     그 결과에서 가상 마디줄 좌표만 지우면 마디 나누기(build_score_model)가 원래대로 한 줄 = 한 마디로 합친다.
#   좌표: .omr·ctx는 Audiveris 좌표(업스케일 배율 uf), 그림은 원본 좌표 — 그릴 때만 ÷uf.
# ---------------------------------------------------------------------------
import os
import re
import zipfile

import cv2
import numpy as np


def _sheet_xml(omr_path):
    try:
        z = zipfile.ZipFile(omr_path)
        name = next(n for n in z.namelist() if re.search(r"sheet#1/sheet#1\.xml$", n))
        return z.read(name).decode("utf-8", "replace")
    except Exception:
        return ""


def _mxl_note_count(mxl_path):
    try:
        z = zipfile.ZipFile(mxl_path)
        x = next(z.read(n).decode("utf-8", "replace") for n in z.namelist()
                 if n.endswith(".xml") and "META" not in n)
        return len(re.findall(r"<note[\s>]", x))
    except Exception:
        return -1


_ITEM = re.compile(r'<([\w-]+) ([^>]*?id="\d+"[^>]*)>\s*<bounds x="(-?\d+)" y="(-?\d+)" w="(\d+)" h="(\d+)"')


def inventory(omr_path):
    """.omr에서 화음(음표·쉼표)·빔·박자표 상자. 반환 dict 또는 None."""
    x = _sheet_xml(omr_path)
    if not x:
        return None
    chords, beams, times, heads = [], [], [], []
    for tag, _attr, a, b, w, h in _ITEM.findall(x):
        box = (int(a), int(b), int(a) + int(w), int(b) + int(h))
        if tag in ("head-chord", "rest-chord"):
            chords.append(box)
        elif tag in ("beam", "beam-hook", "small-beam"):
            beams.append(box)
        elif tag.startswith("time-"):
            times.append(box)
        elif tag == "head":
            heads.append(box)
    return dict(chords=chords, beams=beams, times=times, heads=heads)


def lost_ratio(res):
    """(찾은 화음 수, 내보낸 음 수). 판단에 쓸 수 없으면 None."""
    inv = inventory(res.omr_path) if res.omr_path else None
    if not inv:
        return None
    return len(inv["chords"]), _mxl_note_count(res.mxl_path)


def needs_retry(res):
    r = lost_ratio(res)
    if not r:
        return False
    n_ch, n_out = r
    return n_ch >= 12 and 0 <= n_out < 0.75 * n_ch


def make_cut_image(img_bgr, res, ctx, step_il=10.0):
    """박자표를 지우고 가상 마디줄을 그은 그림(원본 좌표)과 줄별 가상 마디줄 x(Audiveris 좌표)."""
    inv = inventory(res.omr_path)
    uf = res.upscale_factor or 1.0
    groups = ctx.get("staff_groups") or {}
    if not inv or not groups:
        return None, {}
    out = img_bgr.copy()
    H, W = out.shape[:2]
    sty = []                                    # (line, top, bot, il)
    for line, gl in groups.items():
        for ys in gl:
            if len(ys) >= 5:
                sty.append((line, float(ys[0]), float(ys[4]), (ys[4] - ys[0]) / 4.0))
    if not sty:
        return None, {}
    il_all = float(np.median([s[3] for s in sty]))

    def line_of(box):
        cy = (box[1] + box[3]) / 2.0
        best = min(sty, key=lambda s: 0 if s[1] - 3 * s[3] <= cy <= s[2] + 3 * s[3] else
                   min(abs(cy - s[1]), abs(cy - s[2])))
        return best[0]
    # 1) 박자표 지우기(+ 그 자리 오선 다시 긋기)
    for (a, b, c, d) in inv["times"]:
        x0, y0, x1, y1 = [int(round(v / uf)) for v in (a - 3, b - 3, c + 3, d + 3)]
        cv2.rectangle(out, (max(0, x0), max(0, y0)), (min(W - 1, x1), min(H - 1, y1)), (255, 255, 255), -1)
        for line, gl in groups.items():
            for ys in gl:
                if len(ys) >= 5 and ys[0] - il_all <= (b + d) / 2.0 <= ys[4] + il_all:
                    for y in ys[:5]:
                        cv2.line(out, (max(0, x0), int(round(y / uf))), (min(W - 1, x1), int(round(y / uf))),
                                 (0, 0, 0), max(1, int(round(0.08 * il_all / uf))))
    # 2) 줄(시스템)마다 가상 마디줄
    bars = ctx.get("barlines") or {}
    cuts = {}
    for line in sorted(groups):
        gl = [ys for ys in groups[line] if len(ys) >= 5]
        if not gl:
            continue
        il = (gl[0][4] - gl[0][0]) / 4.0
        cs = sorted((c for c in inv["chords"] if line_of(c) == line), key=lambda c: c[0])
        if len(cs) < 6:
            continue
        real = sorted(b for b in (bars.get(line) or []) if isinstance(b, (int, float)))
        # 화음이 차지하는 x 구간(모든 보표 공통 — 마디줄은 줄 전체에 같은 자리)
        occ = sorted([(c[0], c[2]) for c in cs] + [(b[0], b[2]) for b in inv["beams"] if line_of(b) == line])
        line_cuts, last = [], cs[0][0]
        for i in range(len(cs) - 1):
            g0 = max(e for s, e in occ if s <= cs[i][2] + 1) if occ else cs[i][2]
            g1 = cs[i + 1][0]
            if g1 - g0 < 0.5 * il:
                continue
            mid = (g0 + g1) / 2.0
            if any(s < mid < e for s, e in occ):
                continue
            prev_real = max([r for r in real if r < mid] + [last])
            nxt_real = min([r for r in real if r > mid] + [10 ** 9])
            if mid - prev_real >= step_il * il and nxt_real - mid >= 2 * il:
                line_cuts.append(mid)
                last = mid
        if not line_cuts:
            continue
        cuts[line] = line_cuts
        th = max(2, int(round(0.12 * il / uf)))
        for ys in gl:
            for cx in line_cuts:
                xx = int(round(cx / uf))
                cv2.line(out, (xx, int(round(ys[0] / uf))), (xx, int(round(ys[4] / uf))), (0, 0, 0), th)
    if not cuts:
        return None, {}
    return out, cuts


def retry(path, img_bgr, res, ctx, work_dir, run_single, cache_get, cache_put, cache_key):
    """조건이 맞으면 가상 마디줄로 다시 인식. 반환 (새 결과, 가상 마디줄{line:[x]}, 알림) 또는 None."""
    if not needs_retry(res):
        return None
    cut_img, cuts = make_cut_image(img_bgr, res, ctx)
    if cut_img is None:
        return None
    p = os.path.join(work_dir, "free_meter_cut.png")
    cv2.imwrite(p, cut_img)
    key = cache_key(p)
    new = cache_get(key)
    if new is None:
        try:
            new = run_single(p, os.path.join(work_dir, "fm"))
        except Exception:
            return None
        if getattr(new, "status", "") == "ok":
            cache_put(key, new)
    if getattr(new, "status", "") != "ok":
        return None
    n_ch, n_old = lost_ratio(res)
    r2 = lost_ratio(new)
    if not r2 or r2[1] < max(n_old + 3, int(1.2 * n_old)):
        return None
    note = (f"마디줄 없이 길게 이어지는 줄이라 Audiveris가 음표 {n_ch}개 가운데 {n_old}개만 내보냈습니다 — "
            f"임시 마디줄을 그어 다시 읽어 {r2[1]}개를 넣었습니다(마디는 원래대로 한 줄 = 한 마디)")
    return new, cuts, note


def drop_virtual_bars(ctx, cuts):
    """다시 읽은 결과의 ctx에서 가상 마디줄 좌표를 지운다 → 한 줄이 다시 한 마디로 합쳐진다."""
    bars = ctx.get("barlines") or {}
    types = ctx.get("barline_types") or {}
    groups = ctx.get("staff_groups") or {}
    removed = 0
    for line, xs in cuts.items():
        gl = groups.get(line) or []
        il = (gl[0][4] - gl[0][0]) / 4.0 if gl and len(gl[0]) >= 5 else 20.0
        keep = []
        for b in bars.get(line) or []:
            if isinstance(b, (int, float)) and any(abs(b - c) <= 0.6 * il for c in xs):
                removed += 1
                tl = types.get(line)
                if isinstance(tl, dict):
                    tl.pop(b, None)
                continue
            keep.append(b)
        if line in bars:
            bars[line][:] = keep
    mi = ctx.get("measure_info") or {}
    if isinstance(mi.get("barlines"), dict) and mi["barlines"] is not bars:
        for line, xs in cuts.items():
            if line in mi["barlines"]:
                mi["barlines"][line] = [b for b in mi["barlines"][line]
                                        if not any(abs(b - c) <= 12 for c in xs)]
    return removed
