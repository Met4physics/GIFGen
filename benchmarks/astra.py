"""Invoke an isolated multimodal judge with a strict JSON output schema."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

BLOCKED_TOOLS = {"command_execution", "mcp_tool_call", "web_search", "collab_tool_call"}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def run_astra(cmd, prompt, timeout=900):
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(prompt, timeout=timeout)
        except BaseException:
            # The slot wrapper launches a separate CLI process for the same request.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def invoke(prompt, images, schema):
    with TemporaryDirectory() as scratch:
        base=Path(scratch)
        write(base/"schema.json", schema)
        answer=base/"answer.json"
        cmd=[sys.executable, str(Path(__file__).with_name("slots.py")),"--json","-s","read-only","--skip-git-repo-check",
             "-C",scratch,"--output-schema",str(base/"schema.json"),"-o",str(answer)]
        for img in images:
            cmd.extend(["-i",str(img)])
        result=run_astra([*cmd,"-"],prompt)
        events=[json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        if result.returncode or not answer.is_file():
            errors=[str(e.get("message",""))[:400] for e in events if e.get("type")=="error"]
            raise RuntimeError(f"exit {result.returncode}: {errors[-1:]}")
        if any(e.get("item",{}).get("type") in BLOCKED_TOOLS for e in events):
            raise ValueError("unexpected tool call")
        return json.loads(answer.read_text())
