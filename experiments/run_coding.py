"""Build once and run the coding experiment in rootless Podman (macOS)."""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
IMAGE = "localhost/thesis-coding-experiment:1"


def main():
    script = HERE / "experiment_coding.py"
    questions = PROJECT_ROOT / "benchmarks" / "QA_benchmark_baseline_no_mask.csv"
    data = PROJECT_ROOT / "project_data" / "stitched" / "object_features.csv"
    results = HERE / "results" / "coding_agent"
    mlflow_dir = HERE / ".mlflow_coding"

    for path in (script, questions, data):
        if not path.is_file():
            raise FileNotFoundError(path)

    results.mkdir(parents=True, exist_ok=True)
    mlflow_dir.mkdir(exist_ok=True)

    # Build only when the image does not yet exist.
    if subprocess.run(["podman", "image", "exists", IMAGE]).returncode != 0:
        subprocess.run(
            ["podman", "build", "-t", IMAGE, str(HERE / "podman")],
            check=True,
        )

    # Matching host and container paths preserve MLflow artifact locations.
    command = [
        "podman", "run", "--rm", "--userns=keep-id",
        "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--http-proxy=false",
        "--memory=3g", "--cpus=3", "--pids-limit=256",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m,mode=1777",
        "-e", "OLLAMA_BASE_URL=http://host.containers.internal:11434/v1",
    ]
    for path in (script, questions, data):
        command.extend(["-v", f"{path}:{path}:ro"])
    for path in (results, mlflow_dir):
        command.extend(["-v", f"{path}:{path}:rw"])

    command.extend([IMAGE, "python", str(script)])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    state = subprocess.check_output(
        ["podman", "machine", "inspect", "--format", "{{.State}}"],
        text=True,
    ).strip()

    if state not in ("running", "stopped"):
        raise RuntimeError(f"Unexpected Podman machine state: {state}")

    started_here = state == "stopped"

    if started_here:
        subprocess.run(["podman", "machine", "start"], check=True)

    try:
        main()
    finally:
        if started_here:
            subprocess.run(["podman", "machine", "stop"])
