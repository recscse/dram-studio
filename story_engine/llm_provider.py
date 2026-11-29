"""Free-tier LLM chain (Groq models in order; Gemini optional) with schema validation and self-repair retries."""
import json
import os
import urllib.request
from typing import Callable, List, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from common import log

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def _gemini(prompt: str, model: str, temperature: float) -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY not set")
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": temperature},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"Gemini returned no content: {str(data)[:300]}") from e


def _groq(prompt: str, model: str, temperature: float) -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY not set")
    from groq import Groq

    resp = Groq(api_key=key).chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=temperature,
        max_tokens=int(os.environ.get("GROQ_MAX_TOKENS", "16000")),
    )
    return resp.choices[0].message.content


_BACKENDS = {"gemini": _gemini, "groq": _groq}


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    return t.strip()


def generate(
    prompt: str,
    schema: Type[T],
    llm_cfg: dict,
    check: Optional[Callable[[T], List[str]]] = None,
    temperature: float = 0.8,
) -> T:
    """Try each configured provider; on invalid output, re-prompt with the errors (self-repair)."""
    chain = llm_cfg.get("chain") or [["groq", "openai/gpt-oss-120b"]]
    repair_tries = int(llm_cfg.get("repair_attempts", 2))
    full_prompt = (
        f"{prompt}\n\nReturn ONLY one JSON object matching this JSON Schema:\n"
        f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )
    errors = []
    for name, model in chain:
        backend = _BACKENDS.get(name)
        if backend is None:
            raise LLMError(f"unknown LLM provider '{name}'")
        p = full_prompt
        for attempt in range(repair_tries + 1):
            try:
                raw = backend(p, model, temperature)
                obj = schema.model_validate(json.loads(_strip_fence(raw)))
                problems = check(obj) if check else []
                if not problems:
                    log(f"LLM: {schema.__name__} OK via {name}/{model}")
                    return obj
                msg = "; ".join(problems[:15])
            except LLMError as e:
                errors.append(f"{name}/{model}: {e}")
                log(f"  ! {name}/{model} unavailable: {e}")
                break
            except (ValidationError, json.JSONDecodeError) as e:
                msg = str(e)[:1500]
            except Exception as e:  # noqa: BLE001  (network / quota)
                if "json_validate_failed" in str(e):  # provider-side malformed JSON: retry, don't give up
                    msg = "your output was not valid JSON; return one complete, valid JSON object"
                    log(f"  ! {name}/{model} produced malformed JSON (attempt {attempt + 1}), retrying")
                    p = f"{full_prompt}\n\n{msg}"
                    errors.append(f"{name}/{model}: malformed JSON")
                    continue
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
                log(f"  ! {name} call failed: {type(e).__name__}: {str(e)[:150]}")
                break
            log(f"  ! {name} output invalid (attempt {attempt + 1}): {msg[:200]}")
            p = f"{full_prompt}\n\nYour previous answer was invalid. Fix these problems:\n{msg}"
            errors.append(f"{name}: {msg[:200]}")
    raise LLMError("all LLM providers failed: " + " | ".join(errors[-6:]))
