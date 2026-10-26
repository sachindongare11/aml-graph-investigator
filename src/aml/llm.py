"""Provider switch for model calls.

AML_LLM_PROVIDER=bedrock (default) uses the Bedrock Converse API through boto3.
AML_LLM_PROVIDER=openai uses any OpenAI-compatible chat endpoint (for example Bedrock Mantle) via OPENAI_BASE_URL and
OPENAI_API_KEY. OpenAIConverse exposes the same `.converse(...)` call the judge, baseline and semantic checker already use.
"""
from __future__ import annotations

import json
import os


def provider() -> str:
    return os.environ.get("AML_LLM_PROVIDER", "bedrock").lower()


def _to_openai_messages(system, messages) -> list[dict]:
    out = [{"role": "system", "content": "\n".join(b["text"] for b in system)}] if system else []
    for m in messages:
        text = "".join(b.get("text", "") for b in m["content"])
        out.append({"role": m["role"], "content": text})
    return out


def inline_refs(schema: dict) -> dict:
    """Resolve local $ref/$defs so models that do not follow references see the full nested shape."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node
    return walk(schema)


class OpenAIConverse:
    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=2, timeout=float(os.environ.get("AML_LLM_TIMEOUT", "120")))
        self.client = client

    def converse(self, modelId, messages, system=None, toolConfig=None, inferenceConfig=None, **_):
        kw = {"model": modelId, "messages": _to_openai_messages(system, messages)}
        ic = inferenceConfig or {}
        if "maxTokens" in ic:                      # reasoning models spend part of the budget thinking; leave room for the answer
            kw["max_completion_tokens"] = ic["maxTokens"] + int(os.environ.get("AML_LLM_REASONING_HEADROOM", "1500"))
        if "temperature" in ic:
            kw["temperature"] = ic["temperature"]
        if toolConfig:
            kw["tools"] = [{"type": "function", "function": {"name": t["toolSpec"]["name"], "description": t["toolSpec"].get("description", ""),
                                                             "parameters": inline_refs(t["toolSpec"]["inputSchema"]["json"])}} for t in toolConfig["tools"]]
            choice = toolConfig.get("toolChoice", {}).get("tool", {}).get("name")
            if choice:
                kw["tool_choice"] = {"type": "function", "function": {"name": choice}}
        r = self.client.chat.completions.create(**kw)
        msg = r.choices[0].message
        content = []
        if msg.content:
            content.append({"text": msg.content})
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            content.append({"toolUse": {"toolUseId": tc.id, "name": tc.function.name, "input": args}})
        u = r.usage
        return {"output": {"message": {"role": "assistant", "content": content}},
                "usage": {"inputTokens": getattr(u, "prompt_tokens", 0), "outputTokens": getattr(u, "completion_tokens", 0)}}


def make_client(region: str = "us-east-1"):
    if provider() == "openai":
        return OpenAIConverse()
    import boto3
    return boto3.client("bedrock-runtime", region_name=region)


def strands_model(model_id: str, region: str, temperature: float, max_tokens: int):
    if provider() == "openai":
        from strands.models.openai import OpenAIModel
        return OpenAIModel(client_args={"api_key": os.environ["OPENAI_API_KEY"], "base_url": os.environ["OPENAI_BASE_URL"]},
                           model_id=model_id, params={"temperature": temperature, "max_completion_tokens": max_tokens})
    from strands.models import BedrockModel
    return BedrockModel(model_id=model_id, region_name=region, temperature=temperature, max_tokens=max_tokens)
