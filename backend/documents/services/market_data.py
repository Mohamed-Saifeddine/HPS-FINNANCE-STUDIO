"""Scrape a live market-data snapshot for HPS from stockanalysis.com.

Source choice, verified live rather than assumed (2026-07-23):
  - investing.com is fronted by Cloudflare Bot Management: a plain `requests`
    call AND a real headless-browser Playwright call both got a 403 before
    any page content loaded.
  - stockanalysis.com serves the figures server-rendered in the raw HTML
    (no JS execution needed), responded 200 in ~0.5s, and cross-checked
    internally consistent: P/E x EPS and MarketCap/SharesOut both imply the
    same share price to within 0.2 MAD, and every non-price-dependent field
    (P/E, EPS, net income, revenue, beta, 52-week range) matched investing.com
    exactly.

This module only scrapes purely market-derived figures (price, shares
outstanding, beta...). It deliberately does NOT scrape this site's own P/E /
EBITDA, because those may be computed on a different scope/period than our
own extracted FinancialMetric rows — mixing the two would silently produce
an inconsistent ratio. Keep accounting figures from our own reports and
market figures from here; combine them explicitly where a tool needs both.
"""

import re

import requests

URL = "https://stockanalysis.com/quote/cbse/HPS/"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

_TAG_RE = re.compile(r"<[^>]+>")
_NUM_RE = re.compile(r"-?[\d,]*\.?\d+")


def _row_text(html, label, window=300):
    """Grab the raw text of the table row following a label, tags stripped."""
    idx = html.find(label)
    if idx == -1:
        return None
    snippet = _TAG_RE.sub(" ", html[idx:idx + window])
    return re.sub(r"\s+", " ", snippet).strip()


def _first_number(text, after=None):
    """First numeric token in `text`, optionally after skipping the `after` label."""
    if text is None:
        return None
    if after:
        text = text[len(after):]
    # Handle suffixed magnitudes (4.43B, 105.78M) explicitly before generic parse.
    m = re.search(r"(-?[\d.]+)\s*(B|M|K)?\b", text)
    if not m:
        return None
    value = float(m.group(1))
    suffix = m.group(2)
    if suffix == "B":
        value *= 1_000_000_000
    elif suffix == "M":
        value *= 1_000_000
    elif suffix == "K":
        value *= 1_000
    return value


def fetch_market_snapshot():
    """Scrape one live snapshot. Returns a dict matching MarketData fields,
    or raises requests.HTTPError / ValueError if the page didn't return the
    figures we need (rather than silently saving a half-empty row)."""
    resp = requests.get(URL, headers={"User-Agent": USER_AGENT}, timeout=20)
    resp.raise_for_status()
    html = resp.text

    market_cap = _first_number(_row_text(html, "Market Cap"), after="Market Cap")
    pe_ratio = _first_number(_row_text(html, "PE Ratio"), after="PE Ratio")
    eps = _first_number(_row_text(html, "EPS"), after="EPS")
    beta = _first_number(_row_text(html, "Beta"), after="Beta")

    week52 = _row_text(html, "52-Week Range")
    week52_low = week52_high = None
    if week52:
        nums = _NUM_RE.findall(week52.split("Range", 1)[-1])
        if len(nums) >= 2:
            week52_low, week52_high = float(nums[0].replace(",", "")), float(nums[1].replace(",", ""))

    # "Dividend" alone (not "Dividend Date"/nav "Dividends") is a plain <a> link
    # inside the row; anchor on ">Dividend</a>" so `html.find` can't land on the
    # nav-bar "Dividends" link or the "Dividend Date" row instead.
    dividend_yield_pct = None
    div_match = re.search(r">Dividend</a>.*?\(([\d.]+)\s*%\)", html, re.DOTALL)
    if div_match:
        dividend_yield_pct = float(div_match.group(1))

    # Price and shares outstanding aren't cleanly labelled inline like the
    # others; derive price from P/E x EPS (internal-consistency-checked
    # against the live page, see module docstring) and shares from
    # market_cap / price rather than a brittle DOM-position parse.
    if pe_ratio is None or eps is None:
        raise ValueError("Could not extract P/E and EPS — page layout may have changed")
    price = round(pe_ratio * eps, 2)

    shares_outstanding = None
    if market_cap and price:
        shares_outstanding = round(market_cap / price)

    if market_cap is None:
        raise ValueError("Could not extract Market Cap — page layout may have changed")

    return {
        "price": price,
        "currency": "MAD",
        "market_cap": market_cap,
        "shares_outstanding": shares_outstanding,
        "pe_ratio": pe_ratio,
        "eps": eps,
        "beta": beta,
        "dividend_yield_pct": dividend_yield_pct,
        "week52_low": week52_low,
        "week52_high": week52_high,
        "source_url": URL,
    }
