import re
import urllib.error
import urllib.request
from datetime import datetime
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

try:
    from bs4 import BeautifulSoup
except ImportError:
    raise SystemExit("beautifulsoup4 is required: pip install -r requirements.txt")

from util import parse_finviz_date

FINVIZ_QUOTE = "https://finviz.com/quote.ashx?t={ticker}"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36 TickerSentimentAnalyzer/1.0"
)
REQUEST_TIMEOUT = 20
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*(AM|PM)$", re.IGNORECASE)


class FetchError(Exception):
    def __init__(self, status=None, message=""):
        self.status = status
        self.message = message
        super().__init__(f"HTTP {status}: {message}" if status else message)


def http_get(url, timeout=REQUEST_TIMEOUT):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise FetchError(status=e.code, message=e.reason) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise FetchError(message=str(e)) from e


def market_today():
    return datetime.now(ZoneInfo("America/New_York")).date()


def parse_news_table(html):
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="news-table")
    if table is None:
        return []
    today = market_today()
    current_date = today
    rows = []
    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if not tds:
            continue
        first = tds[0].get_text(strip=True)
        if _TIME_RE.match(first):
            if len(tds) < 2:
                continue
            published_time = first.upper().replace(" ", "")
            link = tds[1].find("a", href=True)
            if link is None:
                continue
            headline = link.get_text(strip=True)
            if not headline:
                continue
            url = urljoin("https://finviz.com/", link["href"])
            rest = [s for s in tds[1].stripped_strings if s != headline]
            source = " ".join(rest).strip("() ").strip() or None
            rows.append({
                "url": url,
                "headline": headline,
                "source": source,
                "published_date": current_date.isoformat(),
                "published_time": published_time,
            })
        else:
            parsed = parse_finviz_date(first, today)
            if parsed is not None:
                current_date = parsed
    return rows


def _parse_price(value):
    cleaned = re.sub(r"[^0-9.\-]", "", value or "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_fundamentals(html):
    soup = BeautifulSoup(html, "html.parser")
    result = {"current_price": None, "target_price": None, "analyst_rating": None, "raw": {}}
    table = soup.find("table", class_=re.compile("snapshot-table2"))
    if table is not None:
        cells = [td.get_text(strip=True) for td in table.find_all("td")]
        for i in range(0, len(cells) - 1, 2):
            label, value = cells[i], cells[i + 1]
            result["raw"][label] = value
            if label == "Price":
                result["current_price"] = _parse_price(value)
            elif label == "Target Price":
                result["target_price"] = _parse_price(value)
    rating_el = soup.find(class_=re.compile("rating", re.IGNORECASE))
    if rating_el is not None:
        rating = rating_el.get_text(strip=True)
        if rating:
            result["analyst_rating"] = rating
    if result["analyst_rating"] is None and "Analyst Recom" in result["raw"]:
        result["analyst_rating"] = result["raw"]["Analyst Recom"]
    return result
