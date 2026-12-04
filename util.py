import re
from datetime import datetime, timedelta, timezone

_DATE_RE = re.compile(r"^([A-Z][a-z]{2})-(\d{2})-(\d{2})$")


def utcnow():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_finviz_date(label, today):
    label = label.strip()
    if label.lower() == "today":
        return today
    if label.lower() == "yesterday":
        return today - timedelta(days=1)
    m = _DATE_RE.match(label)
    if m:
        month, day, year = m.groups()
        try:
            return datetime.strptime(f"{month}-{day}-20{year}", "%b-%d-%Y").date()
        except ValueError:
            return None
    return None


def backoff_dt(attempts, now):
    hours = min(2 ** max(attempts - 1, 0), 24)
    return now + timedelta(hours=hours)
