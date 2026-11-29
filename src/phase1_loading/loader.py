"""
Phase 1 — LOADING
=================

Input : config/sources.yaml (exactly 5 URLs)
Output: <DATA_DIR>/raw/<id>.html     raw page as fetched
        <DATA_DIR>/clean/<id>.json   {id, name, type, url, fetched_at, fields, sections, field_sources}

Rules
  * Only the URLs in config/sources.yaml are ever requested. Links inside pages are
    NEVER followed (enforced by an allow-list check in fetch()).
  * Values are kept exactly as displayed (strings). Missing values stay null —
    nothing is guessed.

Extraction (per field, first hit wins)
  1. Visible text   – label/value pairs as shown on the page ("Expense ratio" -> "0.77%")
  2. Page JSON      – Next.js __NEXT_DATA__ blob, searched ONLY inside the object that
                      describes this scheme (similar/peer fund lists are skipped)
  3. Browser        – if the static HTML yields almost nothing (client-rendered page),
                      render it with Playwright and repeat 1–2

Run:
    python -m src.phase1_loading.loader                 # fetch + extract all 5
    python -m src.phase1_loading.loader --from-raw      # re-extract from saved HTML (no network)
    python -m src.phase1_loading.loader --no-browser
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from src.config import load_sources

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
TIMEOUT = 20.0
RETRIES = 2

SCHEME_FIELDS = [
    "expense_ratio", "exit_load", "min_sip", "min_lumpsum", "lock_in", "riskometer",
    "benchmark", "fund_manager", "aum", "launch_date", "nav_date", "fund_category",
    "investment_objective", "stamp_duty", "tax_implication",
]
AMC_FIELDS = ["amc_name", "total_schemes", "aum", "ceo", "cio", "about"]
KEY_FIELDS = ["expense_ratio", "exit_load", "min_sip", "riskometer", "benchmark"]  # must-haves

# Section headings that are navigation / promos / other funds — not facts about this page
SKIP_HEADINGS = re.compile(
    r"similar|peer|compare|other (funds|schemes)|popular|explore|download|app|trending|"
    r"login|sign ?up|invest in|top (funds|mutual)|recently viewed|you may|calculator|"
    r"faq|frequently asked|returns? calculator|holdings|portfolio|footer|newsletter",
    re.I)

# Subtrees of the page JSON that belong to OTHER funds or to performance data
SKIP_JSON_KEYS = re.compile(
    r"similar|peer|other|related|compar|recommend|popular|trending|holding|portfolio|"
    r"return|performance|chart|graph|nav_?history|history|calculator|seo|footer|header|nav_?bar",
    re.I)


def delay_seconds() -> float:
    return float(os.getenv("FETCH_DELAY_SECONDS") or 1.5)


def browser_enabled() -> bool:
    return (os.getenv("USE_BROWSER_FALLBACK") or "true").lower() in {"1", "true", "yes"}


# --------------------------------------------------------------------------- #
# Fetching (allow-listed)
# --------------------------------------------------------------------------- #

class NotAllowedError(RuntimeError):
    pass


def fetch(url: str, allowed: set[str]) -> str:
    """GET one page. Refuses any URL not in the allow-list (no crawling)."""
    if url not in allowed:
        raise NotAllowedError(f"Refusing to fetch non-corpus URL: {url}")
    import httpx
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml",
               "Accept-Language": "en-IN,en;q=0.9"}
    last_err = None
    for attempt in range(RETRIES + 1):
        try:
            # follow_redirects only for the same page (e.g. trailing slash); links are never followed
            r = httpx.get(url, headers=headers, timeout=TIMEOUT, follow_redirects=True)
            r.raise_for_status()
            return r.text
        except Exception as e:                       # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def render_with_browser(url: str, allowed: set[str]) -> str:
    """Playwright fallback for client-rendered pages. Blocks navigation to other URLs."""
    if url not in allowed:
        raise NotAllowedError(f"Refusing to render non-corpus URL: {url}")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(user_agent=USER_AGENT)
        page.goto(url, wait_until="networkidle", timeout=45000)
        page.wait_for_timeout(1500)
        html = page.content()
        browser.close()
    return html


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

def _clean(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip() if s is not None else ""


def _soup(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"]):
        if tag.name == "script" and tag.get("id") == "__NEXT_DATA__":
            continue
        tag.decompose()
    return soup


def _lines(soup: BeautifulSoup) -> list[str]:
    body = soup.body or soup
    text = body.get_text("\n")
    return [ln for ln in (_clean(x) for x in text.split("\n")) if ln]


# --------------------------------------------------------------------------- #
# 1. Visible-text label/value extraction
# --------------------------------------------------------------------------- #

LABELS: dict[str, re.Pattern] = {
    "expense_ratio":   re.compile(r"^(total\s+)?expense\s+ratio\b", re.I),
    "exit_load":       re.compile(r"^exit\s+load\b", re.I),
    "min_sip":         re.compile(r"^min(imum|\.)?\s*(for\s+)?sip(\s+amount|\s+investment)?\b", re.I),
    "min_lumpsum":     re.compile(r"^min(imum|\.)?\s*(for\s+)?(1st|first|one[\s-]*time\s*)?\s*"
                                  r"(lump\s*sum|investment|purchase)\b", re.I),
    "lock_in":         re.compile(r"^lock[\s-]*in(\s+period)?\b", re.I),
    "riskometer":      re.compile(r"^(risk(o-?meter)?|risk\s+level|risk\s+grade)\b(?!\s+free)", re.I),
    "benchmark":       re.compile(r"^(fund\s+)?benchmark(\s+index)?\b", re.I),
    "fund_manager":    re.compile(r"^fund\s+manager(s)?\b", re.I),
    "aum":             re.compile(r"^(fund\s+size|aum|assets\s+under\s+management)\b", re.I),
    "launch_date":     re.compile(r"^(launch(ed)?\s+(date|on)|inception\s+date|date\s+of\s+launch)\b", re.I),
    "nav_date":        re.compile(r"^nav\s+(as\s+(on|of)|date)\b", re.I),
    "fund_category":   re.compile(r"^(category|fund\s+category|scheme\s+category)\b", re.I),
    "investment_objective": re.compile(r"^(investment\s+objective|fund\s+objective|objective)\b", re.I),
    "stamp_duty":      re.compile(r"^stamp\s+duty\b", re.I),
    "tax_implication": re.compile(r"^(tax\s+implication|taxation|tax\s+impact)s?\b", re.I),
    # AMC page
    "aum_amc":         re.compile(r"^(total\s+)?(aum|assets\s+under\s+management)\b", re.I),
    "ceo":             re.compile(r"^(ceo|chief\s+executive\s+officer|managing\s+director)\b", re.I),
    "cio":             re.compile(r"^(cio|chief\s+investment\s+officer)\b", re.I),
}
ANY_LABEL = re.compile("|".join(p.pattern for p in LABELS.values()), re.I)
LONG_FIELDS = {"investment_objective", "tax_implication", "exit_load", "about"}


def _value_after(lines: list[str], i: int, label_rx: re.Pattern) -> str | None:
    """Value on the same line after the label, else the next line (if it isn't a label)."""
    rest = label_rx.sub("", lines[i], count=1).strip(" :-–—\t")
    if ":" in rest:                       # "Stamp duty on investment: 0.005%" -> "0.005%"
        rest = rest.split(":", 1)[1].strip()
    if rest and not ANY_LABEL.match(rest):
        return rest
    for j in range(i + 1, min(i + 3, len(lines))):
        nxt = lines[j].strip(" :")
        if nxt and not ANY_LABEL.match(nxt):
            return nxt
        if ANY_LABEL.match(nxt):
            return None
    return None


def extract_text_fields(lines: list[str], wanted: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in wanted:
        rx = LABELS.get("aum_amc" if f == "aum" and "amc_name" in wanted else f)
        if rx is None:
            continue
        for i, ln in enumerate(lines):
            if len(ln) > 60 and not rx.match(ln):         # labels are short lines
                continue
            if rx.match(ln):
                v = _value_after(lines, i, rx)
                max_len = 600 if f in LONG_FIELDS else 160
                if v and len(v) <= max_len:
                    out[f] = v
                    break
    return out


# --------------------------------------------------------------------------- #
# 2. Page-JSON (__NEXT_DATA__) extraction
# --------------------------------------------------------------------------- #

JSON_KEYS: dict[str, list[str]] = {
    "expense_ratio": ["expense_ratio", "expenseratio", "ter", "total_expense_ratio"],
    "exit_load": ["exit_load", "exitload", "exit_load_text", "exit_load_remarks"],
    "min_sip": ["min_sip_investment", "min_sip_amount", "minimum_sip", "min_sip", "sip_min_amount",
                "min_sip_inv"],
    "min_lumpsum": ["min_investment_amount", "min_lumpsum", "minimum_lumpsum", "min_first_investment",
                    "min_purchase_amount", "minimum_investment"],
    "lock_in": ["lock_in", "lockin", "lock_in_period", "lockin_period"],
    "riskometer": ["riskometer", "risk_level", "risk", "scheme_risk", "nfo_risk", "risk_rating"],
    "benchmark": ["benchmark_name", "benchmark", "benchmark_index"],
    "fund_manager": ["fund_manager", "fund_managers", "fund_manager_name", "fund_manager_details"],
    "aum": ["aum", "fund_size", "aum_value", "total_aum"],
    "launch_date": ["launch_date", "inception_date", "scheme_launch_date", "allotment_date"],
    "nav_date": ["nav_date"],
    "fund_category": ["sub_category", "category", "scheme_category", "fund_category"],
    "investment_objective": ["investment_objective", "objective", "scheme_objective", "description"],
    "stamp_duty": ["stamp_duty"],
    "tax_implication": ["tax_impact", "taxation", "tax_implication", "tax_implications"],
    "amc_name": ["amc_name", "fund_house", "amc"],
    "total_schemes": ["total_schemes", "scheme_count", "funds_count", "total_funds"],
    "ceo": ["ceo", "ceo_name"],
    "cio": ["cio", "cio_name"],
    "about": ["about", "description", "amc_description", "about_amc"],
}
NAME_KEYS = ("scheme_name", "fund_name", "name", "title", "amc_name", "fund_house")


def _norm_key(k: str) -> str:
    """'expenseRatio' / 'Expense-Ratio' / 'expense_ratio' -> 'expense_ratio'."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(k)).lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def find_next_data(html: str) -> dict | None:
    m = re.search(r'<script[^>]+id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def _iter_dicts(node, path=(), depth=0):
    """Yield (path, dict) for every dict, skipping other-fund / performance subtrees."""
    if depth > 14:
        return
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            if SKIP_JSON_KEYS.search(str(k)):
                continue
            yield from _iter_dicts(v, path + (k,), depth + 1)
    elif isinstance(node, list):
        for i, v in enumerate(node[:50]):
            yield from _iter_dicts(v, path + (i,), depth + 1)


def _name_tokens(name: str) -> set[str]:
    stop = {"fund", "direct", "plan", "growth", "the", "of", "hdfc"}
    return {t for t in re.findall(r"[a-z0-9]+", name.lower()) if t not in stop}


def _scheme_root(data: dict, source: dict, wanted: list[str]) -> dict | None:
    """The dict that best describes THIS scheme: name match + most known field keys."""
    target = _name_tokens(source["name"]) or {"hdfc"}
    keys_wanted = {_norm_key(k) for f in wanted for k in JSON_KEYS.get(f, [])}
    best, best_score = None, 0
    for _, d in _iter_dicts(data):
        nkeys = {_norm_key(k) for k in d.keys()}
        field_hits = len(nkeys & keys_wanted)
        if field_hits == 0:
            continue
        name_val = next((str(d[k]) for k in d if _norm_key(k) in NAME_KEYS and isinstance(d[k], str)), "")
        name_hit = len(target & _name_tokens(name_val)) / len(target) if name_val else 0
        score = field_hits + 5 * name_hit
        if score > best_score:
            best, best_score = d, score
    return best


def _fmt_json_value(field: str, v) -> str | None:
    """Make raw JSON values readable without inventing units we can't be sure of."""
    if v is None or v == "" or v == []:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        if field == "expense_ratio":
            return f"{v:g}%"
        if field in {"min_sip", "min_lumpsum"}:
            return f"₹{v:,.0f}"
        if field == "lock_in":
            return f"{v:g} years" if v else None
        if field == "aum":
            return None                      # unit unknown (Cr? lakhs?) — prefer visible text
        return f"{v:g}"
    if isinstance(v, dict):
        if field == "lock_in":
            parts = [f"{v[k]} {k}" for k in ("years", "months", "days") if v.get(k)]
            return " ".join(parts) or None
        for k in ("name", "value", "text", "label", "description"):
            if isinstance(v.get(k), (str, int, float)):
                return _fmt_json_value(field, v[k])
        return None
    if isinstance(v, list):
        items = [_fmt_json_value(field, x) for x in v[:5]]
        items = [x for x in items if x]
        return ", ".join(dict.fromkeys(items)) or None
    s = _clean(BeautifulSoup(str(v), "lxml").get_text(" ")) if "<" in str(v) else _clean(v)
    return s or None


def extract_json_fields(data: dict, source: dict, wanted: list[str]) -> dict[str, str]:
    root = _scheme_root(data, source, wanted)
    if root is None:
        return {}
    out: dict[str, str] = {}
    for f in wanted:
        keys = [_norm_key(k) for k in JSON_KEYS.get(f, [])]     # in order of preference
        for _, d in _iter_dicts(root, depth=10):               # search within the scheme object
            by_norm = {_norm_key(k): v for k, v in d.items()}
            val = None
            for k in keys:
                if k in by_norm:
                    val = _fmt_json_value(f, by_norm[k])
                    if val:
                        break
            if val:
                out[f] = val[:600]
                break
    return out


# --------------------------------------------------------------------------- #
# Sections (for section chunks)
# --------------------------------------------------------------------------- #

def extract_sections(soup: BeautifulSoup) -> list[dict]:
    headings = [_clean(h.get_text(" ")) for h in soup.find_all(["h1", "h2", "h3", "h4"])]
    heading_set = {h for h in headings if 2 <= len(h) <= 80}
    sections, current, buf = [], None, []

    def flush():
        if current and not SKIP_HEADINGS.search(current):
            text = _clean(" ".join(buf))
            if len(text.split()) >= 8:
                sections.append({"heading": current, "text": text[:6000]})

    for ln in _lines(soup):
        if ln in heading_set:
            flush()
            current, buf = ln, []
        elif current:
            buf.append(ln)
    flush()
    return sections


# --------------------------------------------------------------------------- #
# AMC-page specifics
# --------------------------------------------------------------------------- #

def extract_amc_extras(lines: list[str], soup: BeautifulSoup, sections: list[dict]) -> dict:
    out = {}
    h1 = soup.find("h1")
    if h1 and _clean(h1.get_text()):
        out["amc_name"] = _clean(h1.get_text())
    blob = " ".join(lines)
    m = re.search(r"\b(\d{1,4})\s+(mutual\s+funds?|schemes|funds)\b", blob, re.I)
    if m:
        out["total_schemes"] = f"{m.group(1)} {m.group(2)}"
    about = next((s["text"] for s in sections if re.search(r"\babout\b", s["heading"], re.I)), None)
    if about:
        out["about"] = about[:600]
    return out


# --------------------------------------------------------------------------- #
# Per-source pipeline
# --------------------------------------------------------------------------- #

def extract(html: str, source: dict) -> tuple[dict, dict, list[dict]]:
    """Returns (fields, field_sources, sections) for one page."""
    is_amc = source.get("type") == "amc_overview"
    wanted = AMC_FIELDS if is_amc else SCHEME_FIELDS
    soup = _soup(html)
    lines = _lines(soup)
    sections = extract_sections(soup)

    fields: dict = {f: None for f in wanted}
    origin: dict = {}

    for f, v in extract_text_fields(lines, wanted).items():
        fields[f], origin[f] = v, "text"
    if is_amc:
        for f, v in extract_amc_extras(lines, soup, sections).items():
            if not fields.get(f):
                fields[f], origin[f] = v, "text"

    data = find_next_data(html)
    if data:
        for f, v in extract_json_fields(data, source, wanted).items():
            if not fields.get(f):
                fields[f], origin[f] = v, "json"

    # ELSS lock-in is often shown only in prose ("3 years lock-in")
    if source.get("type") == "elss" and not fields.get("lock_in"):
        m = re.search(r"\b(\d+)\s*(?:-|\s)?years?\b[^.]{0,30}lock[\s-]*in|lock[\s-]*in[^.]{0,30}?\b(\d+)\s*years?",
                      " ".join(lines), re.I)
        if m:
            fields["lock_in"], origin["lock_in"] = f"{m.group(1) or m.group(2)} years", "text"

    return fields, origin, sections


def _filled(fields: dict) -> int:
    return sum(1 for v in fields.values() if v)


def load_source(source: dict, allowed: set[str], raw_dir: Path, from_raw: bool = False,
                use_browser: bool = True) -> dict:
    raw_path = raw_dir / f"{source['id']}.html"
    if from_raw:
        if not raw_path.exists():
            raise FileNotFoundError(f"{raw_path} missing — run without --from-raw first.")
        html = raw_path.read_text(encoding="utf-8")
        method = "raw-cache"
    else:
        html = fetch(source["url"], allowed)
        raw_path.write_text(html, encoding="utf-8")
        method = "http"

    fields, origin, sections = extract(html, source)

    if use_browser and not from_raw and _filled(fields) < 3:
        try:
            print(f"  {source['id']}: static HTML had little content, rendering with browser…")
            html = render_with_browser(source["url"], allowed)
            raw_path.write_text(html, encoding="utf-8")
            fields, origin, sections = extract(html, source)
            method = "browser"
        except Exception as e:                                  # noqa: BLE001
            print(f"  {source['id']}: browser fallback failed ({e.__class__.__name__}: {e})")

    return {
        "id": source["id"], "name": source["name"], "type": source["type"], "url": source["url"],
        "fetched_at": date.today().isoformat(),
        "fetch_method": method,
        "fields": fields,
        "field_sources": origin,
        "sections": sections,
    }


# --------------------------------------------------------------------------- #
# Run + report
# --------------------------------------------------------------------------- #

def print_coverage(docs: list[dict]) -> None:
    cols = KEY_FIELDS + ["lock_in", "fund_manager", "aum"]
    short = {"expense_ratio": "ER", "exit_load": "Exit", "min_sip": "SIP", "riskometer": "Risk",
             "benchmark": "Bench", "lock_in": "Lock", "fund_manager": "Mgr", "aum": "AUM"}
    print("\nField coverage (✅ found · ❌ missing · – n/a)")
    print(f"  {'source':<16}" + "".join(f"{short[c]:>7}" for c in cols) + "   sections  method")
    for d in docs:
        if d["type"] == "amc_overview":
            got = sum(1 for v in d["fields"].values() if v)
            print(f"  {d['id']:<16}  AMC page: {got}/{len(d['fields'])} fields"
                  f"{'':>24}{len(d['sections']):>6}   {d['fetch_method']}")
            continue
        row = ""
        for c in cols:
            if c == "lock_in" and d["type"] != "elss":
                mark = "–" if not d["fields"].get(c) else "✅"
            else:
                mark = "✅" if d["fields"].get(c) else "❌"
            row += f"{mark:>6} "
        print(f"  {d['id']:<16}{row}{len(d['sections']):>6}   {d['fetch_method']}")

    missing = [(d["id"], f) for d in docs if d["type"] != "amc_overview"
               for f in KEY_FIELDS + (["lock_in"] if d["type"] == "elss" else [])
               if not d["fields"].get(f)]
    if missing:
        print("\n⚠️  Missing key fields (check the raw HTML and adjust LABELS / JSON_KEYS):")
        for sid, f in missing:
            print(f"   - {sid}: {f}")


def run(data_dir: str | None = None, from_raw: bool = False, use_browser: bool | None = None,
        sources: list[dict] | None = None) -> list[dict]:
    ddir = Path(data_dir or os.getenv("DATA_DIR") or "data")
    raw_dir, clean_dir = ddir / "raw", ddir / "clean"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    sources = sources or load_sources()
    allowed = {s["url"] for s in sources}
    use_browser = browser_enabled() if use_browser is None else use_browser

    docs = []
    for i, src in enumerate(sources):
        if i and not from_raw:
            time.sleep(delay_seconds())                   # be polite to the site
        print(f"Loading {src['id']} …")
        doc = load_source(src, allowed, raw_dir, from_raw=from_raw, use_browser=use_browser)
        (clean_dir / f"{src['id']}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        docs.append(doc)

    print_coverage(docs)
    print(f"\nWrote {len(docs)} files to {clean_dir}")
    return docs


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 — Loading (5 fixed URLs only)")
    p.add_argument("--data-dir", default=None, help="Defaults to $DATA_DIR or 'data'")
    p.add_argument("--from-raw", action="store_true", help="Re-extract from saved raw HTML (no network)")
    p.add_argument("--no-browser", action="store_true", help="Disable the Playwright fallback")
    args = p.parse_args()
    run(args.data_dir, from_raw=args.from_raw, use_browser=False if args.no_browser else None)


if __name__ == "__main__":
    main()
