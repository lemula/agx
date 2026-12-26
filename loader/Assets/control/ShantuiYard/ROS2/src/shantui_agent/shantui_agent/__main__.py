"""Build a plan before Unity starts. No ROS command publisher or control loop."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .contract import MAX_INSTRUCTION, MAX_PLAN_BYTES, validate_plan
from .planner import request


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read one Chinese yard instruction from stdin.")
    parser.add_argument("--preview", action="store_true",
                        help="Print the validated Codex plan. Never issues vehicle commands.")
    parser.add_argument("--output", type=Path, help="Write a validated plan atomically.")
    args = parser.parse_args(argv)
    if not args.preview and not args.output:
        parser.error("use --preview or --output FILE")
    try:
        raw = sys.stdin.read(MAX_INSTRUCTION + 2)
        if len(raw) > MAX_INSTRUCTION + 1:
            raise ValueError("Instruction is too long")
        plan = validate_plan(request(raw.strip()))
        text = json.dumps(plan, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
        if len(text.encode("utf-8")) > MAX_PLAN_BYTES:
            raise ValueError("任务文件超过 8 MiB，请分批生成")
        if args.output:
            save(args.output, text)
        if args.preview:
            sys.stdout.write(text)
    except subprocess.TimeoutExpired:
        parser.exit(1, "Planning timeout. No new plan was written.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Planning failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
