"""Search Europe PMC public bibliographic metadata. No private data or keys needed."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
QUERIES = {
    "lead": 'TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:(multilead OR "multi-lead" OR "cross-lead") AND TITLE_ABS:(detection OR delineation OR localization)',
    "pair": 'TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:("lead II" AND V1) AND TITLE_ABS:(algorithm OR delineation OR detection)',
    "history": 'TITLE_ABS:("P wave detection" OR "P-wave detection") AND TITLE_ABS:(adaptive OR template OR interval OR tracking)',
    "mask": 'TITLE_ABS:("ECG delineation" OR "electrocardiogram delineation") AND TITLE_ABS:(segmentation OR "U-Net" OR "encoder-decoder")',
    "veto": 'TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:("ECG delineation" OR "ECG segmentation") AND TITLE_ABS:(rejection OR "confidence" OR "interlead" OR "inter-lead" OR "time lag")',
    "combined": 'TITLE_ABS:("P wave" OR "P-wave") AND TITLE_ABS:(multilead OR "cross-lead" OR "interlead" OR "multi-lead") AND TITLE_ABS:(segmentation OR mask) AND TITLE_ABS:("time lag" OR "time difference" OR "history" OR "hysteresis" OR "fallback")',
}


def search(query, limit=8):
    if not query.strip() or len(query) > 800 or not 1 <= limit <= 50:
        raise ValueError("Provide up to 800 query characters and 1–50 results.")
    url = API + "?" + urlencode(dict(query=query, format="json", pageSize=limit))
    req = Request(url, headers={"User-Agent": "ECG-Peak-Course/1.0"})
    with urlopen(req, timeout=18) as reply:
        raw = json.load(reply)
    hits = []
    for item in raw["resultList"]["result"]:
        source, uid = item["source"], item["id"]
        hits.append({"id": source + ":" + uid, "year": item.get("pubYear"),
                     "title": item.get("title", ""), "doi": item.get("doi", ""),
                     "url": f"https://europepmc.org/article/{source}/{uid}"})
    return {"query": query, "url": url, "count": raw["hitCount"], "hits": hits}


def refresh(path):
    # A failed refresh must never replace the last complete metadata snapshot.
    bundle = {"at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "queries": {}}
    for name, query in QUERIES.items():
        result = search(query)
        bundle["queries"][name] = result
        print(name, result["count"], "hits,", len(result["hits"]), "titles saved", flush=True)
        time.sleep(0.35)
    path = Path(path)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


if __name__ == "__main__":
    refresh(Path(__file__).with_name("europepmc.json"))
