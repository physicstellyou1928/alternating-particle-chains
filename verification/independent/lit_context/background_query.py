#!/usr/bin/env python3
"""OpenAlex title searches for background works (venue, year, DOI, citation counts).
Writes argv[1]/background.json and prints a table."""
import json, sys, os, time, urllib.request, urllib.parse

OUT = sys.argv[1]
titles = [
    ("Ventevogel 1978", "On the configuration of systems of interacting particles with minimum potential energy per particle"),
    ("Ventevogel-Nijboer 1979", "On the configuration of systems of interacting particles with minimum potential energy per particle Nijboer"),
    ("Gardner-Radin 1979", "The infinite-volume ground state of the Lennard-Jones potential"),
    ("Blanc-Lewin 2015", "The crystallization conjecture: a review"),
    ("Cohn-Kumar 2007", "Universally optimal distribution of points on spheres"),
    ("Betermin-Knupfer Born", "On Born's conjecture about optimal distribution of charges for an infinite ionic crystal"),
    ("Betermin-Faulhuber-Knupfer rock-salt", "On the optimality of the rock-salt structure among lattices with charge distributions"),
    ("Betermin-Faulhuber maximal theta", "Maximal theta functions universal optimality of the hexagonal lattice for Madelung-like lattice energies"),
    ("Betermin-Petrache non-CM", "Optimal and non-optimal lattices for non-completely monotone interaction potentials"),
    ("GLL 2009 PRB sharp interface", "Modulated phases of a one-dimensional sharp interface model in a magnetic field"),
    ("GLL 2009 CMP local mean field", "Periodic minimizers in 1D local mean field theory"),
    ("GLL 2006 PRB Ising", "Ising models with long-range antiferromagnetic and short-range ferromagnetic interactions"),
    ("BEGM 2013", "Froth-like minimizers of a non-local free energy functional with competing interactions"),
    ("Muller 1993", "Singular perturbations as a selection criterion for periodic minimizing sequences"),
    ("Chen-Oshita", "Periodicity and uniqueness of global minimizers of an energy functional containing a long-range interaction"),
    ("Knupfer-Muratov-Nolte 2019", "Magnetic domains in thin films with strong perpendicular anisotropy"),
    ("Nielsen-Bhatt-Huse", "Modulated phases in magnetic models frustrated by long-range interactions"),
    ("BKN", "Note on crystallization for alternating particle chains"),
    ("Betermin-Samaj-Travenec 1D fluids", "Equidistant versus bipartite ground states for 1D classical fluids at fixed particle density"),
    ("Hubbard 1978", "Generalized Wigner lattices in one dimension and some applications to tetracyanoquinodimethane (TCNQ) salts"),
]
res = {}
for key, t in titles:
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": t, "per-page": 3})
    d = None
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bg-query/0.1"}), timeout=60) as r:
                d = json.loads(r.read().decode())
            break
        except Exception as e:
            time.sleep(3 * (k + 1))
    hits = []
    for w in (d or {}).get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {})
        hits.append({"title": w.get("title"), "year": w.get("publication_year"), "doi": w.get("doi"),
                     "venue": src.get("display_name"), "cited_by": w.get("cited_by_count"),
                     "authors": [a["author"]["display_name"] for a in w.get("authorships", [])][:5]})
    res[key] = hits
    if hits:
        h = hits[0]
        print(f"{key}: {h['title']!r} | {h['year']} | {h['venue']} | {h['doi']} | cited_by={h['cited_by']} | {', '.join(h['authors'])}")
    else:
        print(key, ": no hit")
    time.sleep(0.5)
json.dump(res, open(os.path.join(OUT, "background.json"), "w"), indent=1)
