# tools/check_page_shift.py
"""[v11.10] 같은 쪽을 1쪽과 2쪽으로 두 번 이어 붙여 그리면 두 그림은 (마디 번호 빼고) 똑같아야 한다.
둘째 쪽부터 자리를 옮기지 않은 기호(페달·옥타브·글리산도·두 보표 빔…)를 그리기 단계에서 바로 잡는다. 여러 번 되풀이된 실수라 검사로 만들었다.
사용: python tools/check_page_shift.py 악보.pdf [쪽,쪽…]"""
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np


def compare(pm, w, h):
    """반환: (다른 화소 수, [(x, y, w, h)] 다른 자리)"""
    import cv2
    from omr_bridge.book import BookState, append_page
    from score import layout as sl, render as sr
    st = BookState()
    for n in (1, 2):
        append_page(st, copy.deepcopy(pm), n, (w, h), None)
    lay = sl.layout_score_world(st.score, st.by_sys, 1.0, 1.0, st.barlines or None, staff_groups=st.staff_groups,
                                staff_left_by_line=st.staff_left, staff_clefs=st.staff_clefs, staff_parts=st.staff_parts)
    lay.header_items = st.header_items
    im = []
    for p in st.pages:
        pv = sl.page_view(lay, p.dy_orig)
        pv.no_measure_numbers = True
        img, lm = sr.render(pv, w, h, F=1, return_margin=True, lyric_y_off=p.dy_orig)
        im.append(np.array(img.convert("L").crop((lm, 0, lm + w, h))))
    d = (np.abs(im[0].astype(int) - im[1]) > 90).astype(np.uint8)
    d = cv2.dilate(cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((9, 9), np.uint8))
    n, _l, s, _c = cv2.connectedComponentsWithStats(d)
    return int(d.sum()), [tuple(int(v) for v in s[i][:4]) for i in range(1, n)]


def main():
    from omr_bridge.book import BookJob
    from omr_bridge.page_builder import build_page
    job = BookJob(sys.argv[1])
    job.prepare()
    bad = 0
    for n in [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(1, job.n_pages + 1):
        job.process_sheet(n)
        doc = job.page_doc(n)
        px, where = compare(build_page(doc, sheet=n), doc.stacked_bgr.shape[1], doc.stacked_bgr.shape[0])
        bad += bool(where)
        print(f"{n}쪽: 다른 자리 {len(where)}곳", where[:8], flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
