"""LLM provider boundary. The core loop only knows `LLM.complete(...) -> Reply`.

Message format (provider-neutral):
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Reply:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class LLM(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply: ...


class AnthropicLLM:
    def __init__(self, model: str | None = None) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("AGENT_MODEL", "claude-haiku-4-5")
        self.name = f"anthropic:{self.model}"

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        resp = self.client.messages.create(
            model=self.model, max_tokens=2048, system=system, tools=tools,
            messages=_to_anthropic(messages),
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [{"id": b.id, "name": b.name, "args": b.input} for b in resp.content if b.type == "tool_use"]
        return Reply(text, calls, {"input_tokens": resp.usage.input_tokens,
                                   "output_tokens": resp.usage.output_tokens})


def _to_anthropic(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if m["content"] else []
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]}
                       for c in m.get("tool_calls", [])]
            out.append({"role": "assistant", "content": blocks})
        else:
            block = ({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                     if m["role"] == "tool" else {"type": "text", "text": m["content"]})
            if out and out[-1]["role"] == "user":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return out


# OpenAI-compatible endpoints. Open-source models via Hugging Face Inference Providers, Ollama or Groq.
OPENAI_COMPATIBLE = {
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN", "openai/gpt-oss-120b"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:7b"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
}


class OpenAILLM:
    def __init__(self, provider: str = "openai", model: str | None = None) -> None:
        import openai

        base_url, key_env, default_model = OPENAI_COMPATIBLE[provider]
        if key_env and not os.environ.get(key_env):
            raise RuntimeError(f"AGENT_PROVIDER={provider} needs {key_env} set")
        self.client = openai.OpenAI(
            base_url=os.environ.get("AGENT_BASE_URL", base_url),
            api_key=os.environ[key_env] if key_env else "ollama",
            max_retries=int(os.environ.get("AGENT_LLM_RETRIES", "6")),  # free tiers 429 often
            timeout=120,
        )
        self.model = model or os.environ.get("AGENT_MODEL", default_model)
        self.name = f"{provider}:{self.model}"

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> Reply:
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                msgs.append({"role": "assistant", "content": m["content"] or None,
                             "tool_calls": [{"id": c["id"], "type": "function",
                                             "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                                            for c in m.get("tool_calls", [])] or None})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                msgs.append(m)
        resp = self.client.chat.completions.create(
            model=self.model, messages=msgs, temperature=0,
            tools=[{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                     "parameters": t["input_schema"]}} for t in tools],
        )
        msg = resp.choices[0].message
        calls = [{"id": c.id, "name": c.function.name, "args": _parse_args(c.function.arguments)}
                 for c in msg.tool_calls or []]
        return Reply(msg.content or "", calls, {"input_tokens": resp.usage.prompt_tokens,
                                                "output_tokens": resp.usage.completion_tokens})


def _parse_args(raw: str | dict) -> dict:
    """Small open models sometimes emit malformed JSON; pass it on so schema validation reports it."""
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except ValueError:
        return {"_unparseable_arguments": raw}


def make_llm(provider: str | None = None) -> LLM:
    provider = provider or os.environ.get("AGENT_PROVIDER", "scripted")
    if provider == "anthropic":
        return AnthropicLLM()
    if provider in OPENAI_COMPATIBLE:
        return OpenAILLM(provider)
    from agent.scripted import ScriptedLLM

    return ScriptedLLM()
