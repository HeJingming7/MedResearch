import asyncio
from urllib.parse import parse_qs

import httpx
import pytest

from harness.tools.pubmed import PubMedSearchTool
from harness.tools.registry import ToolRegistry

XML = b'''<?xml version="1.0"?><!DOCTYPE PubmedArticleSet SYSTEM "https://example.invalid/not-loaded.dtd">
<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
<ArticleTitle>A <i>trial</i></ArticleTitle><Abstract><AbstractText Label="METHODS">Test</AbstractText>
<AbstractText Label="RESULTS">No <b>effect</b></AbstractText></Abstract>
<AuthorList><Author><ForeName>Ada</ForeName><LastName>Test</LastName></Author><Author><CollectiveName>Group</CollectiveName></Author></AuthorList>
<Journal><Title>Journal</Title><JournalIssue><PubDate><MedlineDate>2024 Winter</MedlineDate></PubDate></JournalIssue></Journal>
<PublicationTypeList><PublicationType>Clinical Trial</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/test</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>'''


def tool_for(ids=None, xml=XML, failure=None):
    calls = []
    def respond(request):
        calls.append(request)
        assert request.url.host == "eutils.ncbi.nlm.nih.gov"
        assert not request.url.query
        if failure:
            if isinstance(failure, int):
                return httpx.Response(failure)
            raise failure
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["123"] if ids is None else ids}})
        return httpx.Response(200, content=xml)
    return PubMedSearchTool(transport=httpx.MockTransport(respond)), calls


@pytest.mark.asyncio
async def test_parse_and_protocol():
    tool, calls = tool_for(["123", "123"])
    registry = ToolRegistry()
    registry.register(tool)
    assert registry.to_openai_format()[0]["function"]["name"] == "pubmed_search"
    result = await tool.execute(None, {"query": "trial", "max_results": 2})
    assert result.error is None and result.data["status"] == "ok"
    record, = result.data["records"]
    assert record["title"] == "A trial"
    assert record["abstract"] == "METHODS: Test\nRESULTS: No effect"
    assert record["authors"] == ["Ada Test", "Group"]
    assert record["doi"] == "10.1/test" and record["publication_date"] == "2024 Winter"
    assert record["journal"] == "Journal" and record["publication_types"] == ["Clinical Trial"]
    assert record["source"] == "pubmed" and record["retrieved_at"]
    assert record["pubmed_url"] == "https://pubmed.ncbi.nlm.nih.gov/123/"
    assert len(calls) == result.data["request_count"] == 2
    assert parse_qs(calls[1].content.decode())["id"] == ["123"]


@pytest.mark.asyncio
async def test_empty():
    tool, calls = tool_for([])
    result = await tool.search("unknown")
    assert result.data["status"] == "no_results" and len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("query,limit,status", [(" ", 1, "invalid_query"), ("x", 21, "invalid_limit"), ("x", 0, "invalid_limit"), ("x", True, "invalid_limit")])
async def test_invalid_input(query, limit, status):
    tool, calls = tool_for()
    assert (await tool.search(query, limit)).data["status"] == status
    assert not calls


@pytest.mark.asyncio
async def test_missing_fields_and_partial():
    tool, _ = tool_for(["123", "456"], b'<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article><ArticleTitle>Title</ArticleTitle></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>')
    result = await tool.search("x")
    assert result.data["status"] == "partial" and result.data["missing_pmids"] == ["456"]
    record = result.data["records"][0]
    assert record["doi"] is record["abstract"] is record["publication_date"] is None
    assert record["authors"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,status", [(429, "rate_limited"), (500, "http_error"), (503, "http_error"), (302, "http_error"), (httpx.ReadTimeout("secret"), "timeout"), (httpx.ConnectError("secret"), "network_error")])
async def test_errors(failure, status):
    tool, calls = tool_for(failure=failure)
    result = await tool.search("secret query")
    assert result.data["status"] == status and len(calls) == 1
    assert "secret" not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("xml", [b'<broken', b'<ERROR>bad</ERROR>', b'<!DOCTYPE PubmedArticleSet [<!ENTITY x "expanded">]><PubmedArticleSet>&x;</PubmedArticleSet>'])
async def test_unsafe_xml(xml):
    tool, _ = tool_for(xml=xml)
    assert (await tool.search("x")).data["status"] == "invalid_response"


@pytest.mark.asyncio
async def test_cap_and_batch():
    tool, calls = tool_for([str(n) for n in range(1, 21)])
    result = await tool.search("x", 10)
    assert len(result.data["pmids"]) == 10 and len(calls) == 2
    assert len(parse_qs(calls[1].content.decode())["id"][0].split(",")) == 10


@pytest.mark.asyncio
async def test_shared_rate_limit(monkeypatch):
    import harness.tools.pubmed as module
    sleeps = []
    async def sleep(delay):
        sleeps.append(delay)
    monkeypatch.setattr(module, "_NEXT_REQUEST", 0)
    monkeypatch.setattr(module.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(module.asyncio, "sleep", sleep)
    await asyncio.gather(*(module._rate_limit() for _ in range(4)))
    assert sleeps == pytest.approx([0, .35, .70, 1.05])


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [[], {"esearchresult": []}, {"esearchresult": {"idlist": ["bad-id"]}}])
async def test_invalid_search_response(payload):
    tool = PubMedSearchTool(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)))
    assert (await tool.search("x")).data["status"] == "invalid_response"
