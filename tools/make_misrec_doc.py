# -*- coding: utf-8 -*-
"""[v7.10] omr_bridge/misrec.py의 분류표로 docs/오인식_분류표.md를 만든다.
   python tools/make_misrec_doc.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr_bridge import misrec as mr          # noqa: E402

HISTORY = [  # (날짜, 버전, 곡 수, 틀린 마디, 틀린 곡, 마디 검산 %, 차이 덩어리)
    ("12-08", "4.60", 582, 152, 82, 98.7, 4476),
    ("12-09", "5.00", 584, 122, 69, 99.0, 4155),
    ("12-10", "6.40", 584, 76, 46, 99.4, 2834),
    ("12-11", "6.51", 584, 85, 54, 99.3, 2505),
    ("12-14", "6.81", 584, 72, 45, 99.4, 2686),
    ("12-14", "6.82", 584, 63, 41, 99.6, 2346),
]
TYPE_NAMES = {"head": "음표 머리", "dot": "점", "hline": "가로줄(붙임줄·쐐기·쉼표 네모)", "symbol": "작은 기호",
              "moved": "자리만 다름", "big": "큰 덩어리", "vline": "세로줄"}


def build():
    L = []
    A = L.append
    A("# 콩나물지기 오인식 분류표\n")
    A("> 이 문서는 `omr_bridge/misrec.py`의 표에서 `tools/make_misrec_doc.py`가 만든다. 고칠 때는 표를 고치고 다시 만든다.\n")
    A("지금까지의 일괄 검증(584곡 × 6회)과 화면 검토에서 나온 오인식을 유형별로 묶고, 유형마다 "
      "**Audiveris가 읽었는지 · 왜 안 보였는지 · 어떻게 고쳤는지 · 고친 곳**을 적었다. "
      "새 검증 결과가 오면 같은 코드를 찾아 그 방법부터 적용한다.\n")
    A("## 1. 코드 체계\n")
    A("코드 = **분류 글자 + 두 자리 번호** (예: `D03` = 길이 분류의 셋째 유형).\n")
    A("| 글자 | 분류 | 유형 수 |\n|---|---|---|")
    for g, name in mr.GROUPS:
        A(f"| {g} | {name} | {sum(1 for c in mr.CATALOG if c[0] == g)} |")
    A("\n상태: " + " · ".join(f"**{v}**" for v in mr.STATE_LABELS.values()) + "\n")
    A("- **자동**: 불러올 때 프로그램이 스스로 고친다.\n- **붓·제안**: 주황 점선을 누르거나 제안 음표를 두 번 클릭해 한 번에 넣는다."
      "\n- **손으로**: 편집기에서 직접 고친다.\n- **미해결**: 아직 방법이 없다.\n")
    n_state = {}
    for c, e in mr.CATALOG.items():
        n_state[e["state"]] = n_state.get(e["state"], 0) + 1
    A("전체 " + str(len(mr.CATALOG)) + "개 유형 — " + ", ".join(f"{mr.STATE_LABELS[k]} {v}" for k, v in n_state.items()) + "\n")
    A("## 2. 한눈에 보기\n")
    A("| 코드 | 증상 | 상태 | 버전 | 보기 |\n|---|---|---|---|---|")
    for c, e in mr.CATALOG.items():
        A(f"| {c} | {e['name']} | {mr.STATE_LABELS[e['state']]} | {e['since']} | {e['ex']} |")
    A("\n## 3. 유형별 자세히\n")
    for g, name in mr.GROUPS:
        A(f"### {g}. {name}\n")
        for c, e in mr.CATALOG.items():
            if c[0] != g:
                continue
            A(f"**{c} {e['name']}** — {mr.STATE_LABELS[e['state']]}, v{e['since']}\n")
            A(f"- Audiveris 쪽: {e['aud']}\n- 처리: {e['fix']}\n- 고친 곳: `{e['where']}`\n- 보기: {e['ex']}\n")
    A("## 4. 검증 결과에서 코드 찾기\n")
    A("일괄 검증(v7.10부터)은 결과 폴더에 `causes.csv`를 함께 쓴다 — 틀린 마디마다 상태(넘침·부족), 성부별 길이 설명, "
      "**후보 코드**(가능성 높은 순). `blobs.csv`에도 덩어리 유형별 후보 코드가 붙는다. "
      "`python tools/classify_batch.py <결과 폴더 또는 보낸 zip>`으로 코드별 집계를 본다.\n")
    A("틀린 마디의 후보 코드는 이렇게 정한다.\n")
    A("| 단서 | 후보 코드 |\n|---|---|")
    A("| 읽히지 않은 머리가 남음 | N03 |")
    A("| 첫 마디·끝 마디가 '부족' | A07 |")
    A("| 한 성부는 넘치고 다른 성부는 모자람 | V03 · V01 |")
    A("| '넘침' + 빔 없는 4분음표가 있음 | D01 (그다음 D02 · D05 · T02 · N01) |")
    A("| '넘침' + 넘친 양이 1/3박 단위 | D06 |")
    A("| 길이는 맞는데 혼자 떨어진 성부 음 | D02 |")
    A("| '부족' + 두 성부 | R02 · R01 · V03 |")
    A("| '부족' + 모자란 양이 어떤 음의 절반 | D03 |")
    A("| 그 밖의 '부족' | R01 · N03 · D03 · T03 |")
    A("| 곡의 절반 넘는 마디가 같은 양만큼 틀림 | T03 · T01 · T04 (곡 단위) |")
    A("\n차이 덩어리 유형의 후보 코드:\n")
    A("| 덩어리 유형 | 후보 코드 |\n|---|---|")
    for t, cs in mr.BLOB_CODES.items():
        A(f"| {t} ({TYPE_NAMES.get(t, t)}) | {' · '.join(cs)} |")
    A("\n## 5. 일괄 검증 흐름(584곡)\n")
    A("| 날짜 | 버전 | 곡 | 틀린 마디 | 틀린 곡 | 마디 검산 | 차이 덩어리 |\n|---|---|---|---|---|---|---|")
    for d, v, n, bm, bs, pct, bl in HISTORY:
        A(f"| {d} | v{v} | {n} | {bm} | {bs} | {pct}% | {bl:,} |")
    A("\n## 6. 아직 남은 것\n")
    for c, e in mr.CATALOG.items():
        if e["state"] in ("open", "manual", "brush"):
            A(f"- `{c}` {e['name']} — {mr.STATE_LABELS[e['state']]}: {e['fix']} ({e['ex']})")
    A("")
    return "\n".join(L)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "docs", "오인식_분류표.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(build())
    print(out)
