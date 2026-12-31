# tools/check_bar_rest.py
"""[v11.21] 온마디 쉼표가 있는 마디를 여러 박자로 내보내, 쉼표 뒤에 적는 성부의 시작이 0박인지 본다.
쓰는 법: python tools/check_bar_rest.py"""
import sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omr_bridge import truth                                   # noqa: E402
from score.model import Element, Measure, Score                 # noqa: E402
from score.musicxml import score_to_element                     # noqa: E402

bad = 0
for beats, bt in ((2, 4), (3, 4), (4, 4), (3, 8), (6, 8), (9, 8), (12, 8), (3, 2), (4, 2)):
    m = Measure(number=1, system=1)
    r = Element(kind="rest", duration_base=1, dotted=False)
    n = Element(kind="note", duration_base=4, dotted=False, step="C", octave=3)
    r.staff_no, n.staff_no, r.src_x, n.src_x = 1, 2, 10, 10
    r.home = n.home = None
    r.voice_no, n.voice_no = 1, 2
    m.elements = [r, n]
    s = Score(measures=[m])
    s.beats, s.beat_type = beats, bt
    s.staff_parts, s.staff_clefs = {1: [0, 0]}, {1: ["G", "F"]}
    m.system = 1
    on = [k[0] for k in truth.notes(score_to_element(s))[0]]
    ok = on == [Fraction(0)]
    bad += not ok
    print(f"{beats}/{bt}", on, "OK" if ok else "틀림")
sys.exit(bool(bad))
