"""Run one agent experiment; save CSV results and MLflow traces.

MLflow UI (from MSc_Thesis/):
    Terminal: uv run mlflow ui --backend-store-uri "sqlite:///experiments/.mlflow/mlflow.db"
    Browser: http://127.0.0.1:5000
"""

import asyncio
import csv
import hashlib
import json
import logging
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.pydantic_ai
import ollama
import pandas as pd
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import ModelResponse, RetryFeedbackPart, ToolReturnPart
from pydantic_ai.usage import RunUsage

# 1. EXPERIMENT SETTINGS
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent
QUESTIONS_FILE = PROJECT_ROOT / "benchmarks" / "QA_ahmad08_benchmark.csv"
DATA_FILE = PROJECT_ROOT / "project_data" / "Tile_08" / "Tile_08_object_features.csv"

AGENT_DESIGN = "baseline_agent"
BASE_MODEL = "gemma4:e2b-it-qat"  # Use an explicit Ollama model:tag
CONTEXT_WINDOW_TOKENS = 30000  # None = Ollama default
MODEL_SETTINGS = {"temperature": 0.0, "seed": 42, "thinking": True}  # {} = defaults
AGENT_RETRIES = {}  # Optional: {"output": 1, "tools": 1}
QUESTION_TIMEOUT_SECONDS = 300  # None = no question timeout
QUESTION_LIMIT = 3  # None = all questions
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434/v1")

MODEL_NAME = BASE_MODEL
if CONTEXT_WINDOW_TOKENS is not None:
    MODEL_NAME = f"{BASE_MODEL}-ctx{CONTEXT_WINDOW_TOKENS}"
MODEL_IDENTIFIER = f"ollama:{MODEL_NAME}"

# 2. PROMPT STRUCTURE
PROMPT_TEMPLATE = "{question}\n\nData:\n{data_text}"

# 3. MLFLOW INITIALIZATION
MLFLOW_DIR = EXPERIMENT_DIR / ".mlflow"
MLFLOW_DIR.mkdir(exist_ok=True)
mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")

EXPERIMENT_NAME = "agent-experiments"
if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
    mlflow.create_experiment(
        EXPERIMENT_NAME, artifact_location=(MLFLOW_DIR / "artifacts").as_uri()
    )
mlflow.set_experiment(EXPERIMENT_NAME)
mlflow.pydantic_ai.autolog(silent=True)
logging.getLogger("mlflow.tracing.export.async_export_queue").setLevel(logging.WARNING)

# 4. AGENT ARCHITECTURE
agent = Agent(
    MODEL_IDENTIFIER,
    model_settings=MODEL_SETTINGS or None,
    retries=AGENT_RETRIES or None,
)

COLUMNS = [
    "run_id", "trace_id", "timestamp", "design", "model_name", "settings",
    "question_index", "question", "answer", "reasoning", "status", "error",
    "latency_seconds", "input_tokens", "output_tokens", "total_tokens",
    "llm_request_count", "tool_call_count", "context_window_tokens",
    "peak_context_usage_percent_estimated", "observed_retries",
]


async def main():
    # 5. LOAD INPUTS AND PREPARE OLLAMA BEFORE MEASURING
    questions = pd.read_csv(QUESTIONS_FILE)["question"][:QUESTION_LIMIT]
    data_text = pd.read_csv(DATA_FILE).to_csv(index=False)

    client = ollama.Client(host=os.environ["OLLAMA_BASE_URL"].removesuffix("/v1"))
    try:
        available_models = client.list().models
    except ConnectionError:
        print("Starting Ollama...", flush=True)
        subprocess.Popen(
            ["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        async with asyncio.timeout(30):
            while True:
                try:
                    available_models = client.list().models
                    break
                except ConnectionError:
                    await asyncio.sleep(1)

    if CONTEXT_WINDOW_TOKENS is not None and not any(
        model.model == MODEL_NAME for model in available_models
    ):
        client.create(
            model=MODEL_NAME, from_=BASE_MODEL,
            parameters={"num_ctx": CONTEXT_WINDOW_TOKENS},
        )
    client.generate(model=MODEL_NAME, prompt="", keep_alive=-1)
    loaded_model = next(
        (model for model in client.ps().models if model.model == MODEL_NAME),
        None,
    )
    if loaded_model is None:
        raise RuntimeError(f"Ollama model not loaded: {MODEL_NAME}")
    actual_context_window = loaded_model.context_length
    if (
        CONTEXT_WINDOW_TOKENS is not None
        and actual_context_window != CONTEXT_WINDOW_TOKENS
    ):
        raise RuntimeError(
            f"Ollama context {actual_context_window} differs from {CONTEXT_WINDOW_TOKENS}"
        )

    # Record only explicitly configured overrides.
    config = {}
    if MODEL_SETTINGS:
        config["model_settings"] = MODEL_SETTINGS
    if AGENT_RETRIES:
        config["agent_retries"] = AGENT_RETRIES
    if QUESTION_TIMEOUT_SECONDS is not None:
        config["question_timeout_seconds"] = QUESTION_TIMEOUT_SECONDS
    settings_json = json.dumps(config, sort_keys=True)

    # 6. RUN QUESTIONS AND WRITE CSV INCREMENTALLY
    with mlflow.start_run(run_name=MODEL_IDENTIFIER) as run:
        mlflow.log_params({
            "agent_design": AGENT_DESIGN, "model_name": MODEL_IDENTIFIER,
            "settings": settings_json, "context_window_tokens": actual_context_window,
            "questions_sha256": hashlib.sha256(QUESTIONS_FILE.read_bytes()).hexdigest(),
            "data_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })

        run_timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        run_timestamp = run_timestamp.replace(":", "-")
        output_file = (
            EXPERIMENT_DIR / "results" / AGENT_DESIGN / MODEL_NAME.replace(":", "-")
            / f"experiment_results_{run_timestamp}.csv"
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            with output_file.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
                writer.writeheader()
                for question_index, question in enumerate(questions, 1):
                    prompt = PROMPT_TEMPLATE.format(question=question, data_text=data_text)
                    usage = RunUsage()
                    answer = reasoning = error = trace_id = ""
                    question_timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                    start_time = time.perf_counter()
                    with capture_run_messages() as messages:
                        try:
                            with mlflow.start_span("question", span_type="CHAIN") as span:
                                trace_id = span.trace_id
                                span.set_inputs({
                                    "question_index": question_index,
                                    "question": question,
                                })
                                try:
                                    result = await asyncio.wait_for(
                                        agent.run(prompt, usage=usage),
                                        timeout=QUESTION_TIMEOUT_SECONDS,
                                    )
                                    answer = str(result.output)
                                finally:
                                    reasoning = "\n\n".join(
                                        message.thinking for message in messages
                                        if isinstance(message, ModelResponse) and message.thinking
                                    )
                                    span.set_outputs({"answer": answer, "reasoning": reasoning})
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"

                    response_usages = [
                        message.usage for message in messages
                        if isinstance(message, ModelResponse)
                    ]

                    # Count retry-related message parts, not transport-level retries.
                    observed_retries = 0
                    for message in messages:
                        for part in message.parts:
                            if isinstance(part, RetryFeedbackPart):
                                observed_retries += 1
                            elif (
                                isinstance(part, ToolReturnPart)
                                and part.outcome == "retried"
                            ):
                                observed_retries += 1

                    # Leave unavailable token measurements blank, rather than reporting zero.
                    total_usage_available = (
                        usage.requests > 0 and usage.unmeasured_requests == 0
                    )
                    response_usage_complete = bool(response_usages) and all(
                        response_usage.unmeasured_requests == 0
                        for response_usage in response_usages
                    )

                    # Estimate peak context usage from the largest recorded token total.
                    # This is not a direct measurement of Ollama context occupancy.
                    peak_context_usage_percent_estimated = ""
                    if response_usage_complete and actual_context_window:
                        peak_tokens = max(
                            response_usage.input_tokens + response_usage.output_tokens
                            for response_usage in response_usages
                        )
                        peak_context_usage_percent_estimated = round(
                            100 * peak_tokens / actual_context_window, 3
                        )

                    writer.writerow({
                        "run_id": run.info.run_id, "trace_id": trace_id,
                        "timestamp": question_timestamp, "design": AGENT_DESIGN,
                        "model_name": MODEL_IDENTIFIER, "settings": settings_json,
                        "question_index": question_index, "question": question,
                        "answer": answer, "reasoning": reasoning,
                        "status": "failed" if error else "success", "error": error,
                        # Includes tracing and metric processing, but excludes prompt
                        # construction and CSV writing.
                        "latency_seconds": round(time.perf_counter() - start_time, 3),
                        "input_tokens": usage.input_tokens if total_usage_available else "",
                        "output_tokens": usage.output_tokens if total_usage_available else "",
                        "total_tokens": usage.total_tokens if total_usage_available else "",
                        "llm_request_count": usage.requests, "tool_call_count": usage.tool_calls,
                        "context_window_tokens": actual_context_window,
                        "peak_context_usage_percent_estimated": peak_context_usage_percent_estimated,
                        "observed_retries": observed_retries,
                    })
                    csv_file.flush()
                    print(
                        f"question {question_index}: {'failed' if error else 'success'}",
                        flush=True,
                    )
        finally:
            if output_file.exists():
                mlflow.log_artifact(str(output_file), artifact_path="answers")
            mlflow.flush_trace_async_logging()
            client.generate(model=MODEL_NAME, prompt="", keep_alive=0)
        print(f"Results: {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
