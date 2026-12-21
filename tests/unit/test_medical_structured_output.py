"""Fixed, offline inputs; no providers or workflow fixtures."""
import hashlib
import inspect
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ConfigDict

from harness.agents.medical_structured_output import MedicalStructuredOutputHandler, RegenerationIntent
from harness.llm.structured import StructuredOutputRouter, StructuredParseError, _try_parse
from harness.core.context import LLMResponse


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    pmid: str
    quote: str


GOOD = '{"pmid":"123","quote":"unchanged"}'


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)


@pytest.mark.parametrize("text", [GOOD, '```json\n'+GOOD+'\n```', 'Explanation\n'+GOOD+'\nDone', '  '+GOOD+'  '])
def test_unique(text):
    result = MedicalStructuredOutputHandler(enabled=True).process(text, Record, attempt_id="a")
    assert result.value == Record(pmid="123", quote="unchanged")
    assert result.original_response == text
    assert result.original_sha256 == hashlib.sha256(text.encode()).hexdigest()
    assert result.model_calls == 0


@pytest.mark.parametrize("text,code", [
    (GOOD+GOOD, "STRUCTURED_AMBIGUOUS_JSON"),
    ('```json\n'+GOOD+'\n```\n'+GOOD, "STRUCTURED_AMBIGUOUS_JSON"),
    ('{"pmid":"123","pmid":"456","quote":"x"}', "STRUCTURED_DUPLICATE_KEY"),
    ('{"pmid":"123","quote":{"x":1,"x":2}}', "STRUCTURED_DUPLICATE_KEY"),
    ('{"quote":"x"}', "STRUCTURED_SCHEMA_FAILED"),
    ('{"pmid":123,"quote":"x"}', "STRUCTURED_SCHEMA_FAILED"),
    ('{"pmid":"123","quote":NaN}', "STRUCTURED_PARSE_FAILED"),
    ('{"pmid":"123","quote":Infinity}', "STRUCTURED_PARSE_FAILED"),
    ('{"pmid":"123","quote":-Infinity}', "STRUCTURED_PARSE_FAILED"),
    ('{"pmid":"123","quote":1e999}', "STRUCTURED_PARSE_FAILED"),
    (GOOD[:-1], "STRUCTURED_PARSE_FAILED"),
    ('{"quote":"x",}', "STRUCTURED_SCHEMA_FAILED"),
    ('{"pmid":"123","quote":"x","extra":1}', "STRUCTURED_SCHEMA_FAILED"),
])
def test_rejections(text, code):
    result = MedicalStructuredOutputHandler(enabled=True).process(text, Record, attempt_id="a")
    assert result.error_code == code
    assert result.value is None
    assert result.original_response == text
    assert result.model_calls == 0


def test_trailing_comma_preserves_string():
    text = '{"pmid":"123","quote":"literal ,} and ,] and \\"quoted\\"",}'
    result = MedicalStructuredOutputHandler(enabled=True).process(text, Record, attempt_id="a")
    assert result.value.quote == 'literal ,} and ,] and "quoted"'
    assert result.candidate == text[:-2]+'}'
    assert any(e.get('operation') == 'remove_trailing_commas' for e in result.events)


def test_disabled_and_regeneration_guard():
    handler = MedicalStructuredOutputHandler()
    assert handler.process(GOOD, Record, attempt_id="a").value
    assert handler.process('```json\n'+GOOD+'\n```', Record, attempt_id="a").error_code
    assert handler.process(GOOD[:-1]+',}', Record, attempt_id="a").error_code
    with pytest.raises(StructuredParseError, match="STRUCTURED_REGEN_NOT_ADMITTED"):
        handler.request_regeneration(RegenerationIntent("op2", "a", 2))
    with pytest.raises(StructuredParseError, match="STRUCTURED_REGEN_NOT_ADMITTED"):
        MedicalStructuredOutputHandler(enable_regeneration=True)


def test_pure_router_and_safe_error():
    assert StructuredOutputRouter.parse_response(GOOD, Record).pmid == "123"
    with pytest.raises(StructuredParseError) as caught:
        StructuredOutputRouter.parse_response('{"pmid":42,"quote":"SECRET_SENTINEL"}', Record)
    assert 'SECRET_SENTINEL' not in str(caught.value)
    assert caught.value.fields


def test_legacy_generation_contract(monkeypatch):
    router = StructuredOutputRouter()
    monkeypatch.setattr(router, '_try_instructor', AsyncMock(return_value=None))
    provider = AsyncMock()
    provider.complete.side_effect = [LLMResponse(content='invalid'), LLMResponse(content=GOOD)]
    # AsyncMock completes without suspension; no Windows event-loop sockets needed.
    coroutine = router.complete_structured([], Record, provider, max_retries=2)
    with pytest.raises(StopIteration) as completed:
        coroutine.send(None)
    assert completed.value.value.pmid == '123'
    assert provider.complete.await_count == 2
    assert _try_parse('```json\n'+GOOD+'\n```', Record).pmid == '123'
    assert inspect.signature(router.complete_structured).parameters['max_retries'].default == 3
