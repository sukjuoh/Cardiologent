"""PubMed retrieval tool (online RAG via NCBI E-utilities).

Live search over PubMed for evidence supporting clinical reasoning. Used by the
ReAct loop when the local guideline KB is insufficient or recent literature is
wanted. Falls back gracefully (returns an ``error`` field) if offline.

No API key required for low request volume; set ``NCBI_API_KEY`` to raise limits.
"""

from __future__ import annotations

import os
from typing import Dict, List
from xml.etree import ElementTree as ET

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
API_KEY = os.environ.get("NCBI_API_KEY")
TIMEOUT = 15


def _params(**kw) -> Dict:
    kw.update(tool="ppg_agent", email=os.environ.get("NCBI_EMAIL", "ppg-agent@example.com"))
    if API_KEY:
        kw["api_key"] = API_KEY
    return kw


def search_pubmed(query: str, max_results: int = 3) -> Dict:
    """Search PubMed and return titles + abstract snippets for the top hits.

    Parameters
    ----------
    query: free-text clinical query, e.g.
        "photoplethysmography atrial fibrillation R-R variability detection".
    max_results: number of articles to return (kept small for latency).
    """
    try:
        es = requests.get(
            f"{EUTILS}/esearch.fcgi",
            params=_params(db="pubmed", term=query, retmax=max_results, retmode="json", sort="relevance"),
            timeout=TIMEOUT,
        )
        es.raise_for_status()
        ids: List[str] = es.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return {"query": query, "results": [], "note": "no PubMed hits"}

        ef = requests.get(
            f"{EUTILS}/efetch.fcgi",
            params=_params(db="pubmed", id=",".join(ids), retmode="xml"),
            timeout=TIMEOUT,
        )
        ef.raise_for_status()
        return {"query": query, "results": _parse_articles(ef.text, ids)}
    except requests.RequestException as e:
        return {"query": query, "results": [], "error": f"PubMed unavailable: {e}"}


def _parse_articles(xml_text: str, ids: List[str]) -> List[Dict]:
    out: List[Dict] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID") or ""
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract = " ".join(
            "".join(node.itertext()) for node in art.findall(".//Abstract/AbstractText")
        ).strip()
        year = art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or ""
        journal = art.findtext(".//Journal/ISOAbbreviation") or ""
        out.append({
            "pmid": pmid,
            "title": title.strip(),
            "year": year,
            "journal": journal,
            "abstract": (abstract[:600] + "…") if len(abstract) > 600 else abstract,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return out
