# LLM configuration

Two features call an LLM: contextual rule mining (stage 5) and drafting a rule from natural
language in the review workspace. Every other stage runs without one.

VERITY talks to any OpenAI-compatible chat-completions endpoint. Copy the template and fill it in:

```bash
cp .env.example .env
```

| Variable | Default | Meaning |
|---|---|---|
| `VERITY_LLM_BASE_URL` | `http://localhost:8000/v1` | Endpoint URL (the default is a local vLLM server) |
| `VERITY_LLM_API_KEY` | none | API key for the endpoint |
| `VERITY_L2_ORACLE_MODEL` | `Qwen/Qwen3.5-397B-A17B` | Oracle model for stage 5 and rule drafting |
| `VERITY_L2_MAX_WORKERS` | `8` | Parallel model requests in stage 5 |

To serve the default model locally with vLLM:

```bash
vllm serve Qwen/Qwen3.5-397B-A17B --port 8000
```

To check the endpoint:

```bash
curl "$VERITY_LLM_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $VERITY_LLM_API_KEY" \
  -d '{"model": "Qwen/Qwen3.5-397B-A17B", "messages": [{"role": "user", "content": "What is 1+1?"}], "max_tokens": 20}'
```

If port 5001 is taken, start the app on another port: `python run_verity_web.py --port 5057`.
