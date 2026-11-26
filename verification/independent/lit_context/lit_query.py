#!/usr/bin/env python3
"""Literature query: works citing BKN (Betermin-Knupfer-Nolte 2020) via OpenAlex
and Semantic Scholar (with retry/backoff), plus citation counts for background papers.
Writes JSON/TXT outputs into the dl/ directory given as argv[1]."""
import json, sys, time, os, urllib.request, urllib.parse

OUT = sys.argv[1]
UA = {"User-Agent": "lit-query-script/0.1"}

def get(url, tries=6, wait=4.0):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            print("  retry", t, url[:100], e, file=sys.stderr)
            time.sleep(wait * (t + 1))
    return None

def inv_abstract(ii):
    if not ii:
        return ""
    pos = []
    for w, ps in ii.items():
        for p in ps:
            pos.append((p, w))
    return " ".join(w for _, w in sorted(pos))

res = {}
# --- OpenAlex: citing works of BKN
bkn = get("https://api.openalex.org/works/doi:10.1007/s10955-020-02603-2")
res["bkn_openalex"] = {k: bkn.get(k) for k in ["id", "title", "cited_by_count", "publication_year"]}
wid = bkn["id"].split("/")[-1]
cites = []
cursor = "*"
while cursor:
    d = get(f"https://api.openalex.org/works?filter=cites:{wid}&per-page=200&cursor={cursor}")
    if not d:
        break
    for w in d["results"]:
        cites.append({
            "title": w.get("title"), "year": w.get("publication_year"),
            "doi": w.get("doi"),
            "authors": [a["author"]["display_name"] for a in w.get("authorships", [])],
            "venue": (w.get("primary_location") or {}).get("source", {}) and ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "ids": w.get("ids"),
            "abstract": inv_abstract(w.get("abstract_inverted_index")),
            "cited_by_count": w.get("cited_by_count"),
        })
    cursor = d["meta"].get("next_cursor")
    if not d["results"]:
        break
res["openalex_citing"] = cites
print("OpenAlex: BKN cited_by_count =", bkn.get("cited_by_count"), "; citing works fetched:", len(cites))

# --- Semantic Scholar citing works (with backoff)
s2 = None
for t in range(8):
    s2 = get("https://api.semanticscholar.org/graph/v1/paper/arXiv:1804.05743/citations?fields=title,authors,year,externalIds,abstract,venue&limit=100", tries=1)
    if s2 and "data" in s2:
        break
    time.sleep(10 * (t + 1))
res["s2_citing"] = s2
if s2 and "data" in s2:
    print("S2 citing works:", len(s2["data"]))
else:
    print("S2 failed")

# --- citation counts for background papers (OpenAlex by DOI)
bg = {
    "Cohn-Kumar 2007 JAMS": "10.1090/S0894-0347-06-00546-7",
    "Blanc-Lewin 2015 review": "10.4171/EMSS/13",
    "GLL PRB 80 134420 (2009)": "10.1103/PhysRevB.80.134420",
    "BEGM CMP 323 (2013)": "10.1007/s00220-013-1740-z",
    "GLL PRB 74 064420 (2006)": "10.1103/PhysRevB.74.064420",
    "Giuliani-Seiringer CMP 2016": "10.1007/s00220-016-2665-0",
    "Ventevogel 1978 Physica A": "10.1016/0378-4371(78)90036-5",
    "Ventevogel-Nijboer 1979 Physica A": "10.1016/0378-4371(79)90073-6",
    "Gardner-Radin 1979 JSP": "10.1007/BF01009521",
    "Betermin-Faulhuber-Knupfer rock-salt M3AS": "10.1142/S0218202521500068",
    "GLL CMP 286 (2009) periodic minimizers local mean field": "10.1007/s00220-008-0589-z",
    "Cohn-Kumar-Miller-Radchenko-Viazovska Annals 2022": "10.4007/annals.2022.196.3.3",
}
res["background"] = {}
for name, doi in bg.items():
    w = get("https://api.openalex.org/works/doi:" + doi, tries=2)
    if w:
        res["background"][name] = {"title": w.get("title"), "year": w.get("publication_year"), "cited_by_count": w.get("cited_by_count"), "doi": doi}
        print(f"{name}: {w.get('title')!r} ({w.get('publication_year')}) cited_by={w.get('cited_by_count')}")
    else:
        res["background"][name] = None
        print(name, "not found")

with open(os.path.join(OUT, "lit_query.json"), "w") as fh:
    json.dump(res, fh, indent=1)
with open(os.path.join(OUT, "citing_list.txt"), "w") as fh:
    for c in cites:
        fh.write(f"== {c['year']} | {c['title']} | {', '.join(c['authors'])} | {c['venue']} | {c['doi']} | ids={c['ids']}\n   {c['abstract'][:1500]}\n\n")
    if s2 and "data" in s2:
        fh.write("\n\n######## Semantic Scholar ########\n")
        for e in s2["data"]:
            p = e["citingPaper"]
            fh.write(f"== {p.get('year')} | {p.get('title')} | {', '.join(a['name'] for a in p.get('authors', []))} | {p.get('venue')} | {p.get('externalIds')}\n   {(p.get('abstract') or '')[:1500]}\n\n")
print("done")
