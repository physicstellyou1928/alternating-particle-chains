#!/usr/bin/env python3
"""arXiv metadata searches for works related to alternating particle chains / BKN Conjecture 2.7.
Writes a text digest into argv[1]/arxiv_search.txt."""
import sys, os, time, urllib.request, urllib.parse
import xml.etree.ElementTree as ET

OUT = sys.argv[1]
NS = {"a": "http://www.w3.org/2005/Atom"}
queries = [
    'abs:"alternating particle chains"',
    'abs:"alternating chain" AND abs:crystallization',
    'abs:"alternating" AND abs:"crystallization" AND abs:"one-dimensional"',
    'au:Betermin',
    'abs:"two-component" AND abs:"one-dimensional" AND abs:"equidistant"',
    'abs:"completely monotone" AND abs:"alternating"',
    'abs:"universal optimality" AND abs:"alternating"',
    'abs:"Riesz" AND abs:"alternating" AND abs:"chain"',
    'abs:"sharp interface" AND abs:"one-dimensional" AND abs:"periodic"',
    'abs:"ionic" AND abs:"chain" AND abs:"crystallization"',
    'abs:"Gaussian" AND abs:"alternating" AND abs:"charges" AND abs:"lattice"',
    'abs:"Madelung" AND abs:"one-dimensional"',
    'abs:"theta function" AND abs:"alternating" AND abs:"charges"',
    'all:"Knupfer" AND all:"Nolte"',
    'abs:"opposite charges" AND abs:"one-dimensional" AND abs:"minimizer"',
    'abs:"domain walls" AND abs:"equally spaced" AND abs:"one-dimensional"',
]
seen = {}
with open(os.path.join(OUT, "arxiv_search.txt"), "w") as fh:
    for q in queries:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": q, "start": 0, "max_results": 50, "sortBy": "submittedDate", "sortOrder": "descending"})
        data = None
        for t in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "arxiv-search-script/0.1"}), timeout=60) as r:
                    data = r.read()
                break
            except Exception as e:
                print("retry", q, e, file=sys.stderr)
                time.sleep(5 * (t + 1))
        if data is None:
            fh.write(f"### {q}: FAILED\n")
            continue
        root = ET.fromstring(data)
        ents = root.findall("a:entry", NS)
        fh.write(f"\n### QUERY {q}: {len(ents)} results\n")
        print(q, len(ents))
        for e in ents:
            aid = e.find("a:id", NS).text.split("/abs/")[-1]
            title = " ".join(e.find("a:title", NS).text.split())
            auth = ", ".join(a.find("a:name", NS).text for a in e.findall("a:author", NS))
            pub = e.find("a:published", NS).text[:10]
            summ = " ".join(e.find("a:summary", NS).text.split())
            new = aid not in seen
            seen[aid] = title
            fh.write(f"- [{aid}] {pub} {title} -- {auth}\n")
            if new:
                fh.write(f"    {summ[:700]}\n")
        time.sleep(3.5)
print("unique", len(seen))
