"""Run one agent experiment; save CSV results and MLflow traces.

MLflow UI (from MSc_Thesis/):
    Terminal: uv run mlflow ui --backend-store-uri "sqlite:///experiments/.mlflow_coding/mlflow.db"
    Browser: http://127.0.0.1:5000
"""

import asyncio
import csv
import hashlib
import json
import logging
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pydantic_ai
import ollama
import pandas as pd
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import ModelResponse, RetryFeedbackPart, ToolReturnPart
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import IPythonCodeMode
from pydantic_ai_harness.ipython_code_mode import IPythonKernel

# 1. EXPERIMENT SETTINGS
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
QUESTIONS_FILE = PROJECT_ROOT / "benchmarks" / "QA_benchmark_baseline_no_mask.csv"
DATA_FILE = PROJECT_ROOT / "project_data" / "stitched" / "object_features.csv"

AGENT_DESIGN = "coding_agent"
BASE_MODEL = "gemma4:12b-mlx"  # Use an explicit Ollama model:tag
CONTEXT_WINDOW_TOKENS = 30000  # None = Ollama default
SETTINGS = {"temperature": 0.0, "seed": 42, "thinking": True}  # {} = defaults
RETRIES = {}  # Optional: {"output": 1, "tools": 1}
TIMEOUT = 300  # None = no question timeout
CELL_TIMEOUT = 180  # Seconds per generated code call
CODE_RETRIES = 10
QUESTION_LIMIT = None  # None = all questions
os.environ.setdefault("OLLAMA_BASE_URL", "http://host.containers.internal:11434/v1")

MODEL_NAME = (f"{BASE_MODEL}-ctx{CONTEXT_WINDOW_TOKENS}"
              if CONTEXT_WINDOW_TOKENS is not None else BASE_MODEL)
MODEL = f"ollama:{MODEL_NAME}"

# 2. PROMPT STRUCTURE
INSTRUCTIONS = (
    "The dataset is already loaded as a pandas DataFrame named df. "
    "Use Python to analyze df and answer the question. "
    "Do not access other files, shell commands or network services."
)

# 3. MLFLOW INITIALIZATION
MLFLOW_DIR = HERE / ".mlflow_coding"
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
COLUMNS = """run_id trace_id timestamp design model_name settings question_index question
answer reasoning status error latency_seconds input_tokens output_tokens total_tokens
llm_request_count tool_call_count context_window_tokens
peak_context_usage_percent_estimated observed_retries""".split()


async def run_question(question, usage):
    with TemporaryDirectory() as folder:
        shutil.copyfile(DATA_FILE, Path(folder) / "data.csv")
        async with IPythonKernel(cwd=folder) as kernel:
            loaded = await kernel._run_cell(
                "import pandas as pd; df = pd.read_csv('data.csv')",
                silent=True,
            )
            if loaded.outcome != "ok":
                raise RuntimeError(loaded.error)

            agent = Agent(
                MODEL,
                model_settings=SETTINGS or None,
                retries=RETRIES or None,
                instructions=INSTRUCTIONS,
                capabilities=[IPythonCodeMode(
                    kernel=kernel, timeout=CELL_TIMEOUT, max_retries=CODE_RETRIES,
                )],
            )
            return await agent.run(question, usage=usage)


async def main():
    # 5. LOAD INPUTS AND PREPARE OLLAMA BEFORE MEASURING
    questions = pd.read_csv(QUESTIONS_FILE)["question"][:QUESTION_LIMIT]

    client = ollama.Client(host=os.environ["OLLAMA_BASE_URL"].removesuffix("/v1"))
    models = client.list().models

    if CONTEXT_WINDOW_TOKENS is not None and not any(
        m.model == MODEL_NAME for m in models
    ):
        client.create(
            model=MODEL_NAME, from_=BASE_MODEL,
            parameters={"num_ctx": CONTEXT_WINDOW_TOKENS},
        )
    client.generate(model=MODEL_NAME, prompt="", keep_alive=-1)
    loaded = next((m for m in client.ps().models if m.model == MODEL_NAME), None)
    if loaded is None:
        raise RuntimeError(f"Ollama model not loaded: {MODEL_NAME}")
    context = loaded.context_length
    if CONTEXT_WINDOW_TOKENS is not None and context != CONTEXT_WINDOW_TOKENS:
        raise RuntimeError(f"Ollama context {context} differs from {CONTEXT_WINDOW_TOKENS}")

    config = {
        "coding_cell_timeout_seconds": CELL_TIMEOUT,
        "coding_max_retries": CODE_RETRIES,
        "latency_includes_kernel_setup_and_cleanup": True,
    }
    if SETTINGS:
        config["model_settings"] = SETTINGS
    if RETRIES:
        config["agent_retries"] = RETRIES
    if TIMEOUT is not None:
        config["question_timeout_seconds"] = TIMEOUT
    settings = json.dumps(config, sort_keys=True)

    # 6. RUN QUESTIONS AND WRITE CSV INCREMENTALLY
    with mlflow.start_run(run_name=MODEL) as run:
        mlflow.log_params({
            "agent_design": AGENT_DESIGN, "model_name": MODEL,
            "settings": settings, "context_window_tokens": context,
            "questions_sha256": hashlib.sha256(QUESTIONS_FILE.read_bytes()).hexdigest(),
            "data_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })
        
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds").replace(":", "-")
        output = (HERE / "results" / AGENT_DESIGN / MODEL_NAME.replace(":", "-")
                / f"experiment_results_{timestamp}.csv")
        output.parent.mkdir(parents=True, exist_ok=True)

        try:
            with output.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()
                for i, question in enumerate(questions, 1):
                    usage = RunUsage()
                    answer = reasoning = error = trace_id = ""
                    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                    start = time.perf_counter()
                    with capture_run_messages() as messages:
                        try:
                            with mlflow.start_span("question", span_type="CHAIN") as span:
                                trace_id = span.trace_id
                                span.set_inputs({"question_index": i, "question": question})
                                try:
                                    task = run_question(question, usage)
                                    result = (await asyncio.wait_for(task, TIMEOUT)
                                              if TIMEOUT is not None else await task)
                                    answer = str(result.output)
                                finally:
                                    reasoning = "\n\n".join(
                                        m.thinking for m in messages
                                        if isinstance(m, ModelResponse) and m.thinking
                                    )
                                    span.set_outputs({"answer": answer, "reasoning": reasoning})
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"

                    responses = [m.usage for m in messages if isinstance(m, ModelResponse)]
                    retries = sum(
                        isinstance(p, RetryFeedbackPart)
                        or (isinstance(p, ToolReturnPart) and p.outcome == "retried")
                        for m in messages for p in m.parts
                    )
                    known = usage.requests > 0 and usage.unmeasured_requests == 0
                    complete = bool(responses) and all(u.unmeasured_requests == 0 for u in responses)
                    context_used = (
                        round(100 * max(u.input_tokens + u.output_tokens for u in responses)
                              / context, 3)
                        if complete and context else ""
                    )
                    writer.writerow({
                        "run_id": run.info.run_id, "trace_id": trace_id,
                        "timestamp": timestamp, "design": AGENT_DESIGN,
                        "model_name": MODEL, "settings": settings,
                        "question_index": i, "question": question,
                        "answer": answer, "reasoning": reasoning,
                        "status": "failed" if error else "success", "error": error,
                        "latency_seconds": round(time.perf_counter() - start, 3),
                        "input_tokens": usage.input_tokens if known else "",
                        "output_tokens": usage.output_tokens if known else "",
                        "total_tokens": usage.total_tokens if known else "",
                        "llm_request_count": usage.requests, "tool_call_count": usage.tool_calls,
                        "context_window_tokens": context,
                        "peak_context_usage_percent_estimated": context_used,
                        "observed_retries": retries,
                    })
                    f.flush()
                    print(f"question {i}: {'failed' if error else 'success'}", flush=True)
        finally:
            if output.exists():
                mlflow.log_artifact(str(output), artifact_path="answers")
            mlflow.flush_trace_async_logging()
            client.generate(model=MODEL_NAME, prompt="", keep_alive=0)
        print(f"Results: {output}")


if __name__ == "__main__":
    asyncio.run(main())
