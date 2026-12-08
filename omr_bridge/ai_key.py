# omr_bridge/ai_key.py
# ---------------------------------------------------------------------------
# [v6.00] AI 글자 읽기용 API 키 보관.
#   · API 키는 '암호문으로 잠근 덩어리(BLOB)'로만 프로그램에 들어 있다(ai_key_blob.py). 키 원문은 어디에도 없다.
#   · 쓰는 사람은 '암호문'만 입력한다. 암호문이 맞아야 키가 풀린다(틀리면 풀리지 않고, 틀렸다는 것만 안다).
#   · 잠그기: tools/make_ai_key.py (키 주인이 자기 PC에서 한 번 실행 → 나온 덩어리를 ai_key_blob.py에 넣는다)
# 방식(표준 라이브러리만): scrypt로 암호문 → 열쇠 64바이트(암호화 32 + 확인 32),
#   HMAC-SHA256 카운터 흐름으로 XOR, 암호화한 뒤 HMAC으로 확인(틀린 암호문·손상 감지).
# ⚠ 저장소가 공개이므로 덩어리는 누구나 볼 수 있다 — 안전은 '암호문의 길이'에 달려 있다(짧으면 대입으로 풀린다).
#   암호문을 아는 사람은 키 원문도 꺼낼 수 있다 → 키에 사용 한도를 걸어 두고, 새면 키를 바꾼 뒤 다시 잠근다.
# ---------------------------------------------------------------------------
import base64
import hashlib
import hmac
import os

_MAGIC = b"SPK1"
_N, _R, _P = 1 << 15, 8, 1


def _derive(passphrase: str, salt: bytes) -> bytes:
    return hashlib.scrypt(passphrase.strip().encode("utf-8"), salt=salt, n=_N, r=_R, p=_P,
                          maxmem=128 * 1024 * 1024, dklen=64)


def _stream(key: bytes, nonce: bytes, n: int) -> bytes:
    out, i = b"", 0
    while len(out) < n:
        out += hmac.new(key, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest()
        i += 1
    return out[:n]


def seal(api_key: str, passphrase: str) -> str:
    """키 + 암호문 → 덩어리(글자)."""
    salt, nonce = os.urandom(16), os.urandom(12)
    dk = _derive(passphrase, salt)
    data = api_key.strip().encode("utf-8")
    ct = bytes(a ^ b for a, b in zip(data, _stream(dk[:32], nonce, len(data))))
    tag = hmac.new(dk[32:], _MAGIC + salt + nonce + ct, hashlib.sha256).digest()
    return base64.b64encode(_MAGIC + salt + nonce + tag + ct).decode("ascii")


def unseal(blob: str, passphrase: str):
    """덩어리 + 암호문 → 키. 암호문이 틀리거나 덩어리가 없으면 None."""
    try:
        raw = base64.b64decode((blob or "").strip())
        if len(raw) < 4 + 16 + 12 + 32 + 1 or raw[:4] != _MAGIC:
            return None
        salt, nonce, tag, ct = raw[4:20], raw[20:32], raw[32:64], raw[64:]
        dk = _derive(passphrase, salt)
        want = hmac.new(dk[32:], _MAGIC + salt + nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, want):
            return None
        return bytes(a ^ b for a, b in zip(ct, _stream(dk[:32], nonce, len(ct)))).decode("utf-8")
    except Exception:
        return None


def bundled_blob() -> str:
    try:
        from omr_bridge import ai_key_blob
        return (getattr(ai_key_blob, "BLOB", "") or "").strip()
    except Exception:
        return ""


def has_blob() -> bool:
    return bool(bundled_blob())


def unlock(passphrase: str):
    """프로그램에 들어 있는 덩어리를 암호문으로 푼다 → 키 또는 None."""
    b = bundled_blob()
    if not b or not (passphrase or "").strip():
        return None
    return unseal(b, passphrase)
