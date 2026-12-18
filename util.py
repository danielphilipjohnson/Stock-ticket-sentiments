import re
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

_DATE_RE = re.compile(r"^([A-Z][a-z]{2})-(\d{2})-(\d{2})$")
_TIME_12H_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*(AM|PM)$", re.IGNORECASE)

ET_ZONE = ZoneInfo("America/New_York")


def utcnow():
    return datetime.now(UTC)


def iso(dt):
    return dt.astimezone(UTC).isoformat(timespec="seconds")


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


def md_escape(text):
    """Escape a string for safe interpolation inside a markdown table cell:
    pipes become \\| and newlines become spaces."""
    if text is None:
        return ""
    return str(text).replace("|", "\\|").replace("\n", " ")


def finviz_published_utc(published_date, published_time):
    """finviz published_date (ISO date) + published_time (e.g. '09:30AM') are
    America/New_York wall time -> ISO 8601 UTC string. None when unparseable."""
    if not published_date:
        return None
    try:
        date = datetime.strptime(str(published_date).strip(), "%Y-%m-%d").date()
    except ValueError:
        return None
    hour, minute = 0, 0
    if published_time:
        m = _TIME_12H_RE.match(str(published_time).strip())
        if m:
            hour, minute = int(m.group(1)), int(m.group(2))
            if m.group(3).upper() == "PM" and hour != 12:
                hour += 12
            elif m.group(3).upper() == "AM" and hour == 12:
                hour = 0
        else:
            try:
                t = datetime.strptime(str(published_time).strip(), "%H:%M")
                hour, minute = t.hour, t.minute
            except ValueError:
                return None
    local = datetime(date.year, date.month, date.day, hour, minute, tzinfo=ET_ZONE)
    return iso(local)
