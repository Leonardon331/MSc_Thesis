"""Run an agent experiment and save one CSV with question-level results."""

import asyncio
import csv
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import ollama
import pandas as pd
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import ModelResponse, RetryFeedbackPart, ToolReturnPart
from pydantic_ai.usage import RunUsage

# 1. EXPERIMENT SETTINGS
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
QUESTIONS_FILE = PROJECT_ROOT / "benchmarks" / "QA_ahmad08_benchmark.csv"
DATA_FILE = PROJECT_ROOT / "project_data" / "Tile_08" / "Tile_08_object_features.csv"

AGENT_DESIGN = "baseline_agent"
BASE_MODEL = "gemma4:e2b-it-qat"
CONTEXT_WINDOW_TOKENS = 30000  # None = Ollama default
SETTINGS = {"temperature": 0.0, "seed": 42, "thinking": True}  # {} = defaults
RETRIES = {}  # Optional: {"output": 1, "tools": 1}
TIMEOUT = 300  # None = no question timeout
QUESTION_LIMIT = 3  # None = all questions
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434/v1")

MODEL_NAME = BASE_MODEL
if CONTEXT_WINDOW_TOKENS is not None:
    MODEL_NAME = f"{BASE_MODEL}-ctx{CONTEXT_WINDOW_TOKENS}"
MODEL = f"ollama:{MODEL_NAME}"

# 2. PROMPT STRUCTURE
PROMPT_TEMPLATE = "{question}\n\nData:\n{data_text}"

# 3. AGENT ARCHITECTURE
agent = Agent(MODEL, model_settings=SETTINGS or None, retries=RETRIES or None)


async def main():
    # 4. LOAD INPUTS AND PREPARE OLLAMA
    questions = pd.read_csv(QUESTIONS_FILE)["question"][:QUESTION_LIMIT]
    data_text = pd.read_csv(DATA_FILE).to_csv(index=False)

    client = ollama.Client(host=os.environ["OLLAMA_BASE_URL"].removesuffix("/v1"))
    try:
        models = client.list().models
    except ConnectionError:
        print("Starting Ollama...", flush=True)
        subprocess.Popen(
            ["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        async with asyncio.timeout(30):
            while True:
                try:
                    models = client.list().models
                    break
                except ConnectionError:
                    await asyncio.sleep(1)

    if CONTEXT_WINDOW_TOKENS is not None and not any(m.model == MODEL_NAME for m in models):
        client.create(
            model=MODEL_NAME, from_=BASE_MODEL,
            parameters={"num_ctx": CONTEXT_WINDOW_TOKENS},
        )

    model_size_gb = next(
        m.size for m in client.list().models if m.model == MODEL_NAME
    ) / 1e9

    # Load the model before measuring question latency.
    client.generate(model=MODEL_NAME, prompt="", keep_alive=-1)
    try:
        loaded = next((m for m in client.ps().models if m.model == MODEL_NAME), None)
        if loaded is None:
            raise RuntimeError(f"Ollama model not loaded: {MODEL_NAME}")
        context = loaded.context_length
        if CONTEXT_WINDOW_TOKENS is not None and context != CONTEXT_WINDOW_TOKENS:
            raise RuntimeError(f"Ollama context {context} differs from {CONTEXT_WINDOW_TOKENS}")

        # 5. CONDUCT THE EXPERIMENT AND SAVE RESULTS
        settings = json.dumps({
            "model_settings": SETTINGS,
            "agent_retries": RETRIES,
            "question_timeout_seconds": TIMEOUT,
        }, sort_keys=True)

        timestamp = datetime.now().astimezone().isoformat(timespec="seconds").replace(":", "-")
        output = (HERE / "results" / AGENT_DESIGN / MODEL_NAME.replace(":", "-")
                  / f"experiment_results_{timestamp}.csv")
        output.parent.mkdir(parents=True, exist_ok=True)

        columns = """timestamp design model_name model_size_gb settings question_index question
        answer reasoning status error latency_seconds input_tokens output_tokens
        total_tokens llm_request_count tool_call_count context_window_tokens
        peak_context_usage_percent_estimated observed_retries""".split()

        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()

            for i, question in enumerate(questions, 1):
                prompt = PROMPT_TEMPLATE.format(question=question, data_text=data_text)
                usage = RunUsage()
                answer = error = ""
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

                # Capture available measurements even if a run fails.
                with capture_run_messages() as messages:
                    start = time.perf_counter()
                    try:
                        async with asyncio.timeout(TIMEOUT):
                            result = await agent.run(prompt, usage=usage)
                        answer = str(result.output)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    latency = time.perf_counter() - start

                responses = [m for m in messages if isinstance(m, ModelResponse)]
                reasoning = "\n\n".join(m.thinking for m in responses if m.thinking)
                retries = sum(
                    isinstance(p, RetryFeedbackPart)
                    or (isinstance(p, ToolReturnPart) and p.outcome == "retried")
                    for m in messages for p in m.parts
                )

                # Missing usage is not equivalent to zero tokens.
                known = usage.requests > 0 and usage.unmeasured_requests == 0
                complete = bool(responses) and all(
                    m.usage.unmeasured_requests == 0 for m in responses
                )
                context_used = ""
                if complete and context:
                    # Estimate peak occupancy from the largest single model response.
                    peak_tokens = max(m.usage.total_tokens for m in responses)
                    context_used = round(100 * peak_tokens / context, 3)

                status = "failed" if error else "success"
                writer.writerow({
                    "timestamp": timestamp,
                    "design": AGENT_DESIGN,
                    "model_name": MODEL,
                    "model_size_gb": model_size_gb,
                    "settings": settings,
                    "question_index": i,
                    "question": question,
                    "answer": answer,
                    "reasoning": reasoning,
                    "status": status,
                    "error": error,
                    "latency_seconds": round(latency, 3),
                    "input_tokens": usage.input_tokens if known else "",
                    "output_tokens": usage.output_tokens if known else "",
                    "total_tokens": usage.total_tokens if known else "",
                    "llm_request_count": usage.requests,
                    "tool_call_count": usage.tool_calls,
                    "context_window_tokens": context,
                    "peak_context_usage_percent_estimated": context_used,
                    "observed_retries": retries,
                })
                f.flush()
                print(f"question {i}: {status}", flush=True)
    finally:
        client.generate(model=MODEL_NAME, prompt="", keep_alive=0)

    print(f"Results: {output}")


if __name__ == "__main__":
    asyncio.run(main())
