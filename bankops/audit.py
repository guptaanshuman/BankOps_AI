import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

def write_audit(record: dict, path: str) -> dict:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    record = {"audit_id": str(uuid4()), "timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record

def read_audit(path: str, limit: int = 100) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines()[-limit:]:
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: continue
    return list(reversed(rows))
