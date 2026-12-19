"""Write today's topic names and hierarchy from the public OpenAlex API, in the same shape and class order as
data/topics/topics.json, so it can stand in for it wherever you group works by subfield, field or domain.
data/topics/topics.json stays as the model was trained and benchmarked (3 October 2026): the benchmarks' field
scores are computed with it. Names and places that changed since are listed at
https://help.openalex.org/data/topic-hierarchy-changes/
Usage: python tools/current_topics.py [--out data/topics/topics_current.json] [--api-key KEY]
Prints how many topics differ from topics.json in name, subfield (id or name), field and domain."""
import argparse, json, os, time, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE = os.path.join(HERE, "data", "topics", "topics.json")
SELECT = "id,display_name,description,legacy_keywords,subfield,field,domain"


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 ** k)
    raise RuntimeError(f"failed: {url}")


def short(x):
    return str(x).rsplit("/", 1)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "topics", "topics_current.json"))
    ap.add_argument("--api-key", default=os.environ.get("OPENALEX_API_KEY")); ap.add_argument("--mailto", default=os.environ.get("OPENALEX_MAILTO"))
    a = ap.parse_args()
    extra = {k: v for k, v in (("api_key", a.api_key), ("mailto", a.mailto)) if v}
    live, p = {}, 1
    while True:   # page paging needs no API key (cursor paging does); 4,516 topics is 23 pages
        q = urllib.parse.urlencode({"per-page": 200, "page": p, "sort": "id", "select": SELECT, **extra})
        page = get(f"https://api.openalex.org/topics?{q}")
        for t in page["results"]:
            live[short(t["id"])] = t
        if not page["results"] or len(live) >= page["meta"]["count"]:
            break
        p += 1
    release = json.load(open(RELEASE, encoding="utf-8"))
    missing = [t["id"] for t in release if t["id"] not in live]
    if missing or len(live) != len(release):
        raise SystemExit(f"topic lists differ: {len(release)} in topics.json, {len(live)} from the API, missing {missing[:5]}")
    out, n = [], {"name": 0, "subfield": 0, "field": 0, "domain": 0}
    for r in release:   # keep topics.json's order: class i = topic i
        t = live[r["id"]]
        row = {"id": r["id"], "display_name": t["display_name"], "description": t.get("description"),
               "keywords": [k.strip() for k in (t.get("legacy_keywords") or "").split(";") if k.strip()]}
        for lvl in ("subfield", "field", "domain"):
            row[lvl] = {"id": short(t[lvl]["id"]), "display_name": t[lvl]["display_name"]}
            if row[lvl] != r[lvl]:
                n[lvl] += 1
        n["name"] += row["display_name"] != r["display_name"]
        out.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)   # written like topics.json
    print(f"wrote {len(out):,} topics to {a.out}; differ from topics.json: {n['name']} names, {n['subfield']} subfields "
          f"(id or name), {n['field']} fields, {n['domain']} domains")


if __name__ == "__main__":
    main()
