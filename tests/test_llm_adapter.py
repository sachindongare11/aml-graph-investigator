from types import SimpleNamespace as NS

from aml.llm import OpenAIConverse


class FakeClient:
    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        tc = NS(id="c1", function=NS(name="submit_report", arguments='{"a": 1}'))
        return NS(choices=[NS(message=NS(content="hi", tool_calls=[tc]))], usage=NS(prompt_tokens=7, completion_tokens=3))


def test_converse_maps_request_and_response():
    fake = FakeClient()
    r = OpenAIConverse(fake).converse(
        modelId="m", system=[{"text": "sys"}], messages=[{"role": "user", "content": [{"text": "q"}]}],
        toolConfig={"tools": [{"toolSpec": {"name": "submit_report", "description": "d", "inputSchema": {"json": {"type": "object"}}}}],
                    "toolChoice": {"tool": {"name": "submit_report"}}},
        inferenceConfig={"maxTokens": 50, "temperature": 0})
    kw = fake.calls[0]
    assert kw["messages"][0] == {"role": "system", "content": "sys"} and kw["max_completion_tokens"] == 1550
    assert kw["tool_choice"]["function"]["name"] == "submit_report"
    blocks = r["output"]["message"]["content"]
    assert blocks[0] == {"text": "hi"} and blocks[1]["toolUse"]["input"] == {"a": 1}
    assert r["usage"] == {"inputTokens": 7, "outputTokens": 3}


def test_inline_refs_resolves_nested_definitions():
    from aml.llm import inline_refs
    out = inline_refs({"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": {"type": "object", "properties": {"b": {"type": "string"}}}}})
    assert "$defs" not in out and out["properties"]["a"]["properties"]["b"] == {"type": "string"}
