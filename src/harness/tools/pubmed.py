"""Read-only PubMed metadata retrieval; deliberately not registered with agents.

NCBI requests are limited to <=3/s per process, not across hosts sharing an IP.
No credentials, Settings, LLM or redirects. Only settled transient EFetch HTTP
errors may receive one additional B11-controlled attempt within this retrieval.
"""

import asyncio
import threading
import time
from datetime import UTC, datetime
from xml.etree import ElementTree as ET
from xml.parsers import expat

import httpx

from harness.core.context import AgentContext, ToolResult

_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_LOCK = threading.Lock()
_NEXT_REQUEST = 0.0
_MAX_BYTES = 5_000_000


async def _rate_limit():
    global _NEXT_REQUEST
    with _LOCK:
        now = time.monotonic()
        slot = max(now, _NEXT_REQUEST)
        _NEXT_REQUEST = slot + 0.35
    await asyncio.sleep(max(0, slot - now))


def _text(node):
    return "".join(node.itertext()).strip() if node is not None else ""


def _parse_xml(raw):
    # Allow NCBI's external DOCTYPE declaration, but never resolve it or allow
    # declared entities. Expat checks bytes/encoding before ElementTree parses.
    parser = expat.ParserCreate()

    def reject(*args):
        raise ValueError("Unsafe XML")

    parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.Parse(raw, True)
    root = ET.fromstring(raw)
    if root.tag != "PubmedArticleSet" or root.find(".//ERROR") is not None:
        raise ValueError("Unexpected XML")
    return root


def _records(root, pmids, retrieved_at):
    records = {}
    for item in root.findall("PubmedArticle"):
        citation = item.find("MedlineCitation")
        if citation is None:
            continue
        pmid = _text(citation.find("PMID"))
        if pmid not in pmids or pmid in records:
            continue
        article = citation.find("Article")
        if article is None:
            continue
        sections = []
        for section in article.findall("Abstract/AbstractText"):
            content = _text(section)
            if content:
                label = section.get("Label")
                sections.append(f"{label}: {content}" if label else content)
        authors = []
        for author in article.findall("AuthorList/Author"):
            name = _text(author.find("CollectiveName")) or " ".join(filter(None, (
                _text(author.find("ForeName")) or _text(author.find("Initials")),
                _text(author.find("LastName")), _text(author.find("Suffix")))))
            if name:
                authors.append(name)
        date = article.find("Journal/JournalIssue/PubDate")
        # Preserve source precision (including MedlineDate); never invent day/month.
        publication_date = " ".join(_text(part) for part in date) if date is not None else ""
        doi = next((_text(n) for n in item.findall("PubmedData/ArticleIdList/ArticleId")
                    if n.get("IdType") == "doi" and _text(n)), None)
        records[pmid] = dict(pmid=pmid, doi=doi, title=_text(article.find("ArticleTitle")),
                             abstract="\n".join(sections) or None, authors=authors,
                             journal=_text(article.find("Journal/Title")) or None,
                             publication_date=publication_date or None,
                             publication_types=[_text(n) for n in article.findall("PublicationTypeList/PublicationType") if _text(n)],
                             pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                             source="pubmed", retrieved_at=retrieved_at)
    return [records[p] for p in pmids if p in records]


def expansion_query(query, research_question):
    """Only remove an explicit optional study-design suffix; preserve the core verbatim.

    If the user's question requests that design, or syntax is unrecognised,
    decline expansion. This is not an automatic semantic relevance judgement.
    """
    suffixes = (" AND (randomized controlled trial[pt] OR meta-analysis[pt])",
                " AND randomized controlled trial[pt]", " AND meta-analysis[pt]",
                " randomized controlled trials meta-analysis")
    question = (research_question or "").lower()
    if not question or any(term in question for term in ("random", "trial", "meta-analysis", "meta analysis")):
        return None
    for suffix in suffixes:
        if query.lower().endswith(suffix.lower()):
            core = query[:-len(suffix)].strip()
            if len(core.split()) >= 3 and core.count("(") == core.count(")"):
                return core
    return None


class PubMedSearchTool:
    name = "pubmed_search"
    description = "Search PubMed for up to 20 metadata/abstract records, not full text."
    input_schema = {"type": "object", "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 4000},
        "max_results": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
        "target_papers": {"type": "integer", "minimum": 1, "maximum": 20},
        "research_question": {"type": "string", "minLength": 1, "maxLength": 4000}},
        "required": ["query"], "additionalProperties": False}
    timeout_seconds = 45.0

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None):
        self._transport = transport

    async def execute(self, ctx: AgentContext, args: dict) -> ToolResult:
        return await self.search(**args)

    async def search(self, query: str, max_results: int = 10, target_papers: int | None = None, research_question: str | None = None) -> ToolResult:
        start = time.monotonic()
        data = {"status": "error", "records": [], "pmids": [], "missing_pmids": [],
                "request_count": 0, "content_type": "metadata_and_abstracts"}

        def finish(status, error=None):
            data.update(status=status, elapsed_seconds=round(time.monotonic() - start, 4))
            return ToolResult(data=data, error=error)

        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            return finish("invalid_query", "Query must contain 1 to 4000 characters")
        if type(max_results) is not int or not 1 <= max_results <= 20:
            return finish("invalid_limit", "max_results must be an integer from 1 to 20")
        if target_papers is not None and (type(target_papers) is not int or not 1 <= target_papers <= max_results):
            return finish("invalid_target", "Target must be within candidate limit")
        if target_papers is not None:
            data.update(search_rounds=[], expansion_reason="not_needed")
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=15,
                                         follow_redirects=False) as client:
                async def request(endpoint, params, round_index=1):
                    await _rate_limit()
                    from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS, ControlDenied, ControlStopped
                    controls = ACTIVE_CONTROLS.get()
                    async def send():
                        data["request_count"] += 1
                        # POST keeps the query out of ordinary HTTP URL/access logs.
                        async with client.stream("POST", _BASE + endpoint, data={
                                "db": "pubmed", "tool": "HarnessAgent", **params}) as response:
                            response.raise_for_status()
                            raw = bytearray()
                            async for chunk in response.aiter_bytes():
                                raw.extend(chunk)
                                if len(raw) > _MAX_BYTES:
                                    raise ValueError("Response too large")
                            return bytes(raw)
                    if controls is not None:
                        try:
                            name = "pubmed:" + endpoint + (f":round:{round_index}" if round_index > 1 else "")
                            try:
                                return await controls.execute("http:ncbi:pubmed", name, send, endpoint=endpoint)
                            except httpx.HTTPStatusError as exc:
                                if endpoint != 'efetch.fcgi' or exc.response.status_code not in {429, 502, 503, 504}:
                                    raise
                                # Respect a bounded Retry-After; if absent use 1s.
                                # Dates/long waits are left to a future authorized
                                # workflow, not slept through the MCP deadline.
                                retry_after = exc.response.headers.get('Retry-After', '1')
                                if not retry_after.isdigit() or int(retry_after) > 2:
                                    raise
                                await controls.allow_efetch_retry()
                                await asyncio.sleep(max(1, int(retry_after)))
                                await _rate_limit()
                                await controls.allow_efetch_retry()
                                return await controls.execute("http:ncbi:pubmed", 'pubmed:efetch.fcgi:attempt:2', send, endpoint=endpoint)
                        except ControlDenied:
                            if data["request_count"]:
                                raise ControlStopped("PARTIAL_RETRIEVAL_STOPPED") from None
                            raise
                    return await send()

                import json
                pmids = []
                broad = expansion_query(query.strip(), research_question) if target_papers else None
                queries = [query.strip()] + ([broad] if broad else [])
                all_ids = []
                for index, term in enumerate(queries, 1):
                    if index == 2 and len(pmids) >= target_papers:
                        break
                    round_limit = max_results - len(pmids)
                    audit = dict(query_id=f"search-{index}", query=term, retmax=round_limit,
                                 status="sending", pmids=[], new_pmids=[])
                    if target_papers is not None:
                        data["search_rounds"].append(audit)
                        from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS
                        controls = ACTIVE_CONTROLS.get()
                        if controls is not None:
                            await controls.record_search_round(audit)
                    search = json.loads(await request("esearch.fcgi", {
                        "term": term, "retmax": str(round_limit), "retmode": "json"}, index))
                    if not isinstance(search, dict):
                        raise ValueError("Invalid search response")
                    result = search["esearchresult"]
                    if not isinstance(result, dict):
                        raise ValueError("Invalid search result")
                    if search.get("error") or result.get("ERROR") or result.get("errorlist"):
                        audit["status"] = "failed_known"
                        return finish("upstream_error", "NCBI rejected the search")
                    ids = result["idlist"]
                    if not isinstance(ids, list) or any(not isinstance(p, str) or not p.isascii() or not p.isdigit() for p in ids):
                        raise ValueError("Invalid PMID list")
                    previous = set(pmids)
                    all_ids.extend(ids)
                    pmids = list(dict.fromkeys(pmids + ids))[:max_results]
                    audit.update(status="completed", pmids=ids, new_pmids=[p for p in pmids if p not in previous])
                    if target_papers is not None and controls is not None:
                        await controls.record_search_round(audit)
                    if index == 2:
                        data["expansion_reason"] = "removed_optional_study_design_suffix; core_query_unchanged; relevance_not_semantically_certified"
                if target_papers and len(pmids) < target_papers and not broad:
                    data["expansion_reason"] = "no_safe_deterministic_expansion"
                data["search_returned_count"] = len(all_ids)
                data["search_duplicate_count"] = len(all_ids) - len(set(all_ids))
                data["pmids"] = pmids
                if not pmids:
                    return finish("no_results")
                raw = await request("efetch.fcgi", {"id": ",".join(pmids), "retmode": "xml"})
                data["records"] = _records(_parse_xml(raw), pmids, datetime.now(UTC).isoformat())
                found = {r["pmid"] for r in data["records"]}
                data["missing_pmids"] = [p for p in pmids if p not in found]
                return finish("partial" if data["missing_pmids"] else "ok")
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            data["http_status"] = code
            return finish("rate_limited" if code == 429 else "http_error", f"NCBI HTTP {code}")
        except httpx.TimeoutException:
            from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS, ControlUncertain
            if ACTIVE_CONTROLS.get() is not None:
                raise ControlUncertain("PUBMED_HTTP_OUTCOME_UNKNOWN") from None
            return finish("timeout", "NCBI request timed out")
        except httpx.RequestError:
            from harness.orchestrator.medical_call_controls import ACTIVE_CONTROLS, ControlUncertain
            if ACTIVE_CONTROLS.get() is not None:
                raise ControlUncertain("PUBMED_HTTP_OUTCOME_UNKNOWN") from None
            return finish("network_error", "NCBI connection failed")
        except (ValueError, KeyError, TypeError, ET.ParseError, expat.ExpatError):
            return finish("invalid_response", "Invalid or unsafe NCBI response")
