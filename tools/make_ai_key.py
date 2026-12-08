# tools/make_ai_key.py
# ---------------------------------------------------------------------------
# [v6.00] API 키를 암호문으로 잠가 '덩어리' 한 줄을 만든다(키 주인이 자기 PC에서 실행).
#   python tools/make_ai_key.py            → 키·암호문을 물어보고(화면에 안 보임) 덩어리를 출력
#   python tools/make_ai_key.py --write    → omr_bridge/ai_key_blob.py 에 바로 써 넣는다
# 키 원문은 파일에 남지 않는다. 덩어리만 저장소에 올린다.
# ---------------------------------------------------------------------------
import getpass
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr_bridge import ai_key  # noqa: E402


def main():
    key = getpass.getpass("API 키(sk-ant-…): ").strip()
    if not key.startswith("sk-"):
        print("API 키 모양이 아닙니다(sk-로 시작해야 합니다).")
        return 1
    p1 = getpass.getpass("암호문(지인에게 알려 줄 문장 — 띄어쓰기 포함 16자 이상 권장): ").strip()
    p2 = getpass.getpass("암호문 한 번 더: ").strip()
    if p1 != p2:
        print("두 번 입력한 암호문이 다릅니다.")
        return 1
    if len(p1) < 12:
        print("암호문이 너무 짧습니다(12자 이상). 저장소가 공개라서 짧은 암호문은 대입으로 풀릴 수 있습니다.")
        return 1
    blob = ai_key.seal(key, p1)
    assert ai_key.unseal(blob, p1) == key
    if "--write" in sys.argv:
        f = ROOT / "omr_bridge" / "ai_key_blob.py"
        s = f.read_text(encoding="utf-8")
        s = re.sub(r'^BLOB = ".*"$', f'BLOB = "{blob}"', s, flags=re.M)
        f.write_text(s, encoding="utf-8")
        print(f"써 넣었습니다: {f}")
    else:
        print("\n아래 한 줄을 omr_bridge/ai_key_blob.py 의 BLOB = \"\" 따옴표 안에 붙여 넣으세요:\n")
        print(blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
