# tools/ai_sim.py
# [v6.00] AI 글자 읽기 시험 도구 — API를 부르지 않고, JSON 파일을 'AI 응답'으로 넣어 본다(저장분 자리에 써 둔다).
#   python tools/ai_sim.py 악보.pdf 응답.json [결과그림.png]     → 저장분에 넣고 불러와서 줄 상태를 보여 준다
#   python tools/ai_sim.py 악보.pdf --dump 폴더                  → API에 보낼 그림들을 폴더에 저장(직접 확인용)
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    from omr_bridge import ai_text, text_locator as tl, ink_check as ik
    from omr_bridge.document_adapter import run_document
    from omr_bridge.page_builder import build_page
    src = sys.argv[1]
    doc = run_document(src)
    gray = ik._gray(doc.stacked_bgr, doc.ctx.get("_upscale_factor") or 1.0)
    imgs, counts = tl.page_images(gray, doc.ctx)
    print("줄마다 보표 수:", counts)
    if sys.argv[2] == "--dump":
        out = Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(imgs):
            (out / f"img{i}.png").write_bytes(b)
        return
    data = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    data["schema"] = ai_text.SCHEMA
    ai_text.cache_put(ai_text.cache_key([imgs[0], repr(counts).encode("ascii")]), data)
    pm = build_page(doc, sheet=1)
    rep = getattr(pm.score, "ai_report", None) or {}
    for r in rep.get("rows") or []:
        print(f"  {r['line'] + 1}줄 {r['staff']}번 보표 {r['kind']:7s} {r['status']:9s} 그림 {r['n_found']} / AI {r['n_ai']}"
              f"{'' if r.get('used') else '  (안 씀)'}")
    for n in pm.notes:
        if "AI" in n:
            print(" ·", n)
    n_ly = sum(len(e.lyrics) for m in pm.score.measures for e in m.elements)
    n_ch = sum(1 for m in pm.score.measures for e in m.elements if getattr(e, "harmony", None))
    print(f"음표에 붙은 가사 {n_ly}개, 코드 {n_ch}개, 곡 정보:",
          [(h['kind'], h['text']) for h in pm.header_items if h.get('src') == 'ai'])
    if len(sys.argv) > 3:
        from tools import compare_render as cr
        lay_args = dict(staves_by_system=pm.by_sys, sx=pm.sx, sy=pm.sy, barlines=pm.barlines,
                        staff_groups=pm.staff_groups, staff_left_by_line=pm.staff_left,
                        staff_clefs=pm.staff_clefs, staff_parts=pm.staff_parts)
        _lay, img, _lm = cr.render_score(doc, pm.score, lay_args, pm.header_items)
        img.save(sys.argv[3])


if __name__ == "__main__":
    main()
