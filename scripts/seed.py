"""데모 기관 생성. 발급된 API 키 원문은 이때 한 번만 출력된다.

사용: uv run python -m scripts.seed [기관 이름]
"""

import secrets
import sys

from app.db import Base, Organization, SessionLocal, engine, hash_api_key


def main(name: str) -> str:
    Base.metadata.create_all(engine)
    raw_key = "mmom_" + secrets.token_urlsafe(24)
    with SessionLocal() as db:
        db.add(Organization(name=name, api_key_hash=hash_api_key(raw_key)))
        db.commit()
    return raw_key


if __name__ == "__main__":
    print(f"X-API-Key: {main(sys.argv[1] if len(sys.argv) > 1 else '데모 검진센터')}")
