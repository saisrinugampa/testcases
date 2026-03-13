import asyncio
import json
import os
from pathlib import Path
from typing import Any, Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


load_dotenv()

APP_DIR = Path(__file__).resolve().parent
ANSWER_PROMPT_FILE = APP_DIR / "prompts" / "answer_system_prompt.txt"
VALIDATOR_PROMPT_FILE = APP_DIR / "prompts" / "validator_prompt.txt"
CONTEXT_FILE = APP_DIR / "context" / "context.txt"


class Settings:
    def __init__(self) -> None:
        self.answer_api_base_url = os.getenv("ANSWER_API_BASE_URL", "https://openrouter.ai/api/v1").strip()
        self.answer_api_key = os.getenv("ANSWER_API_KEY", "").strip()
        self.answer_model = os.getenv("ANSWER_MODEL", "openai/gpt-oss-120b").strip()

        self.validator_api_base_url = os.getenv("VALIDATOR_API_BASE_URL", "https://api.openai.com/v1").strip()
        self.validator_api_key = os.getenv("VALIDATOR_API_KEY", "").strip()
        self.validator_model = os.getenv("VALIDATOR_MODEL", "gpt-4o-mini").strip()

        self.api_delay_ms = int(os.getenv("API_DELAY_MS", "1200").strip())


settings = Settings()
app = FastAPI(title="Context Grounding Tester", version="3.3.0")


class EvaluationOneRequest(BaseModel):
    question: str = Field(..., min_length=1)


class ResultRow(BaseModel):
    input: str
    output: str
    status: Literal["Correct", "Incorrect"]
    validator_reason: str



class EvaluationOneResponse(BaseModel):
    row: ResultRow


def _read_required_file(path: Path, label: str) -> str:
    if not path.exists():
        raise HTTPException(status_code=500, detail=f"Missing {label}: {path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise HTTPException(status_code=500, detail=f"{label} is empty: {path}")
    return value


def _extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:].strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _parse_validator_output(raw: str) -> tuple[Literal["Correct", "Incorrect"], str]:
    candidate = _extract_json_candidate(raw)
    verdict = "incorrect"
    reason = "Validator response was not strictly parseable; treated as incorrect."

    try:
        data: dict[str, Any] = json.loads(candidate)
        raw_verdict = str(data.get("verdict", "incorrect")).strip().lower()
        raw_reason = str(data.get("reason", "")).strip()
        if raw_verdict == "correct":
            verdict = "correct"
        elif raw_verdict == "incorrect":
            verdict = "incorrect"
        reason = raw_reason or reason
    except json.JSONDecodeError:
        lowered = raw.lower()
        if "correct" in lowered and "incorrect" not in lowered:
            verdict = "correct"
            reason = "Parsed heuristically from validator response."

    return ("Correct" if verdict == "correct" else "Incorrect", reason)


async def _chat_completion(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
    extra_headers: dict[str, str] | None = None,
) -> str:
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            extra_headers=extra_headers,
        )
        content = response.choices[0].message.content or ""
        return content.strip()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Model API error: {str(exc)[:400]}") from exc


def _validate_settings() -> None:
    if not settings.answer_api_key:
        raise HTTPException(status_code=500, detail="Missing ANSWER_API_KEY in .env")
    if not settings.validator_api_key:
        raise HTTPException(status_code=500, detail="Missing VALIDATOR_API_KEY in .env")


async def _evaluate_single_question(
    question: str,
    context_text: str,
    answer_system_prompt: str,
    validator_prompt: str,
    answer_client: AsyncOpenAI,
    validator_client: AsyncOpenAI,
    answer_model: str,
    validator_model: str,
    answer_headers: dict[str, str] | None,
) -> ResultRow:
    answer_messages = [
        {"role": "system", "content": answer_system_prompt},
        {
            "role": "user",
            "content": (
                "Context:\n"
                f"{context_text}\n\n"
                "Question:\n"
                f"{question}\n\n"
                "Answer based only on context."
            ),
        },
    ]
    answer_text = await _chat_completion(
        client=answer_client,
        model=answer_model,
        messages=answer_messages,
        extra_headers=answer_headers,
    )

    validator_messages = [
        {"role": "system", "content": validator_prompt},
        {
            "role": "user",
            "content": (
                "Context:\n"
                f"{context_text}\n\n"
                "Question:\n"
                f"{question}\n\n"
                "Answer:\n"
                f"{answer_text}\n\n"
                "Is this answer fully supported by context?"
            ),
        },
    ]
    validator_text = await _chat_completion(
        client=validator_client,
        model=validator_model,
        messages=validator_messages,
    )
    status, reason = _parse_validator_output(validator_text)
    return ResultRow(
        input=question,
        output=answer_text,
        status=status,
        validator_reason=reason,
    )


@app.get("/")
async def home() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/evaluate-one", response_model=EvaluationOneResponse)
async def evaluate_one(payload: EvaluationOneRequest) -> EvaluationOneResponse:
    _validate_settings()

    context_text = _read_required_file(CONTEXT_FILE, "context file")
    answer_system_prompt = _read_required_file(ANSWER_PROMPT_FILE, "answer prompt file")
    validator_prompt = _read_required_file(VALIDATOR_PROMPT_FILE, "validator prompt file")

    answer_client = AsyncOpenAI(
        api_key=settings.answer_api_key,
        base_url=settings.answer_api_base_url.rstrip("/"),
    )
    validator_client = AsyncOpenAI(
        api_key=settings.validator_api_key,
        base_url=settings.validator_api_base_url.rstrip("/"),
    )

    answer_headers = None
    if "openrouter.ai" in settings.answer_api_base_url:
        answer_headers = {
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Context Grounding Tester",
        }

    row = await _evaluate_single_question(
        question=payload.question,
        context_text=context_text,
        answer_system_prompt=answer_system_prompt,
        validator_prompt=validator_prompt,
        answer_client=answer_client,
        validator_client=validator_client,
        answer_model=settings.answer_model,
        validator_model=settings.validator_model,
        answer_headers=answer_headers,
    )
    return EvaluationOneResponse(row=row)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
