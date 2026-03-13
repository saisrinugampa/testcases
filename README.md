# Context Grounding Tester (FastAPI)

This app runs a two-model grounding check:

1. Answer model (OpenRouter) generates an answer from context.
2. Validator model (OpenAI) checks if the answer is grounded in that context.
3. UI marks `Correct` or `Incorrect`.

Request body includes **questions only**.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configure `.env`

Use `.env` only for models, keys, and base URLs:

- `ANSWER_API_BASE_URL=https://openrouter.ai/api/v1`
- `ANSWER_API_KEY=...`
- `ANSWER_MODEL=openai/gpt-oss-120b`
- `VALIDATOR_API_BASE_URL=https://api.openai.com/v1`
- `VALIDATOR_API_KEY=...`
- `VALIDATOR_MODEL=gpt-4o-mini`

## Prompt And Context Files

- Answer prompt: `prompts/answer_system_prompt.txt`
- Validator prompt: `prompts/validator_prompt.txt`
- Context: `context/context.txt`

## Run

```powershell
uvicorn app:app --reload
```

Open UI: `http://127.0.0.1:8000/`

## API

### `POST /api/evaluate`

```json
{
  "questions": ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10"]
}
```
