# tools/make_ai_key.py
# ---------------------------------------------------------------------------
# [v6.00→6.10] API 키를 암호문으로 잠가 '덩어리' 한 줄을 만든다(키 주인이 자기 PC에서 실행).
#   python tools/make_ai_key.py            → 키·암호문을 물어보고(화면에 안 보임) 덩어리를 출력 + 연결 시험
#   python tools/make_ai_key.py --write    → omr_bridge/ai_key_blob.py 에 바로 써 넣는다
#   python tools/make_ai_key.py --check    → ai_key_blob.py 의 덩어리를 암호문으로 풀어 연결만 시험
# 키 원문은 파일에 남지 않는다. 덩어리만 저장소에 올린다(덩어리는 공개돼도 되는 글자, 암호문은 비밀).
# 덩어리는 blob.txt 에도 저장한다(복사하기 쉽게). blob.txt 도 공개돼도 되지만 저장소에는 넣지 않는다.
# ---------------------------------------------------------------------------
import getpass
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omr_bridge import ai_key  # noqa: E402

PASTE_TIP = ("  (입력한 글자는 화면에 보이지 않는 것이 정상입니다. 붙여 넣기는 Ctrl+V 또는 마우스 오른쪽 단추,\n"
             "   그다음 Enter)")


def check_key(key):
    """키로 서버에 짧게 물어본다 → (성공 여부, 설명)."""
    req = urllib.request.Request("https://api.anthropic.com/v1/models?limit=1",
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            json.loads(r.read().decode("utf-8"))
            return True, "연결 성공 — 이 키로 AI 글자 읽기를 쓸 수 있습니다."
    except urllib.error.HTTPError as ex:
        if ex.code in (401, 403):
            return False, f"키가 받아들여지지 않았습니다({ex.code}). 키를 다시 복사해 보세요(앞뒤 빈칸 없이)."
        return False, f"서버가 오류로 답했습니다({ex.code}). 잠시 뒤 다시 시험해 보세요."
    except Exception as ex:
        return False, ("서버에 연결하지 못했습니다(" + type(ex).__name__ + "). 인터넷이 없거나, "
                       "학교망에서 api.anthropic.com 이 막혀 있을 수 있습니다. 집이나 휴대폰 핫스폿에서 다시 시험해 보세요.")


def write_blob(blob):
    f = ROOT / "omr_bridge" / "ai_key_blob.py"
    s = f.read_text(encoding="utf-8")
    s = re.sub(r'^BLOB = ".*"$', f'BLOB = "{blob}"', s, flags=re.M)
    f.write_text(s, encoding="utf-8")
    return f


def main():
    if "--check" in sys.argv:
        if not ai_key.has_blob():
            print("omr_bridge/ai_key_blob.py 에 덩어리가 없습니다. 먼저 --write 로 만드세요.")
            return 1
        print("암호문을 넣으세요." + "\n" + PASTE_TIP)
        key = ai_key.unlock(getpass.getpass("암호문: "))
        if not key:
            print("암호문이 맞지 않습니다.")
            return 1
        ok, msg = check_key(key)
        print(msg)
        return 0 if ok else 1

    print("① API 키를 넣으세요(sk-ant- 로 시작하는 긴 글자)." + "\n" + PASTE_TIP)
    key = getpass.getpass("API 키: ").strip()
    if not key.startswith("sk-"):
        print("API 키 모양이 아닙니다(sk-로 시작해야 합니다). 처음부터 다시 실행하세요.")
        return 1
    print("\n② 지인분들께 알려 드릴 암호문을 정해 넣으세요. 띄어쓰기를 넣은 16자 이상 문장을 권합니다"
          "\n   (예: 아무도 모를 나만의 문장). 대소문자·띄어쓰기까지 그대로 맞아야 풀립니다.")
    p1 = getpass.getpass("암호문: ").strip()
    p2 = getpass.getpass("암호문 한 번 더: ").strip()
    if p1 != p2:
        print("두 번 입력한 암호문이 다릅니다. 처음부터 다시 실행하세요.")
        return 1
    if len(p1) < 12:
        print("암호문이 너무 짧습니다(12자 이상). 저장소가 공개라서 짧은 암호문은 대입으로 풀릴 수 있습니다.")
        return 1
    print("\n③ 잠그는 중…")
    blob = ai_key.seal(key, p1)
    assert ai_key.unseal(blob, p1) == key
    (ROOT / "blob.txt").write_text(blob + "\n", encoding="utf-8")
    print("\n④ 키가 실제로 통하는지 서버에 물어보는 중…")
    ok, msg = check_key(key)
    print("   " + msg)
    if "--write" in sys.argv:
        print(f"\n써 넣었습니다: {write_blob(blob)}")
    print("\n⑤ 아래 한 줄이 '잠근 덩어리'입니다(같은 내용이 blob.txt 파일에도 저장됐습니다).")
    print("   이 덩어리는 공개돼도 괜찮습니다 — 콩나물지기 개발 채팅에 그대로 붙여 보내 주세요.")
    print("   ※ 암호문과 API 키 원문은 어디에도 보내지 마세요.\n")
    print(blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
