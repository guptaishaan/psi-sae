"""Running one Claude agent as a separate headless process, in its own folder, and checking what it read.

Every agent gets a fresh work folder OUTSIDE the project that holds only the files it is allowed to see
(opaque file names). It has one tool, Read. Reads inside the project tree, the Claude config and home are
denied by a permission rule, and after the run the transcript is checked: every file the agent opened
must lie inside its own folder, otherwise the run is marked as a blinding violation.

    run(workdir, prompt, model, log) -> dict(text, json, cost_usd, usage, reads, violation, session_id, ...)
"""
import hashlib
import json
import os
import re
import subprocess
import time

from psi_sae import config as C

# agent work folders: must lie OUTSIDE the repo and the runs directory (set PSI_SAE_AGENT_WORK)
WORK_ROOT = os.environ.get("PSI_SAE_AGENT_WORK", os.path.expanduser("~/psi_sae_agent_work"))
MODELS = {"proposer": "claude-fable-5-2", "tester": "claude-fable-5-2", "scorer": "claude-opus-5-5"}
# AUDIT_LABEL_MODEL replaces the proposer and tester model (used for 28 of the 40 labelled features: Opus 5.5, for cost)
if os.environ.get("AUDIT_LABEL_MODEL"):
    MODELS["proposer"] = MODELS["tester"] = os.environ["AUDIT_LABEL_MODEL"]
DENY = {"permissions": {"deny": [f"Read(/{p}/**)" for p in (C.REPO, C.RUNS, os.path.expanduser("~/.claude"), "/home", "/tmp")]}}
STRIP_ENV = ["CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_ENTRYPOINT",
             "CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_AGENT_SDK_VERSION",
             "CLAUDE_CODE_CHILD_NOTES_DIR", "CLAUDE_PID", "CLAUDE_EFFORT", "AI_AGENT", "CLAUDE_CODE_EXECPATH",
             "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING", "CLAUDE_CODE_ENABLE_TASKS", "CLAUDE_CODE_SESSION_ATTENDED",
             "CLAUDE_CODE_EMIT_STARTUP_TIMING", "CLAUDE_CODE_STARTUP_FAILURE_RESULTS", "CLAUDE_CODE_QUESTION_PREVIEW_FORMAT"]
SYSTEM = ("You are a careful research assistant taking part in a controlled experiment. Use only the files in "
          "your current working directory, which you open with the Read tool. Do not try to open anything "
          "outside it. Follow the output format exactly.")


def claude_bin():
    """Claude Code binary: AUDIT_CLAUDE_BIN, else the newest one shipped with the VS Code extension, else PATH."""
    if os.environ.get("AUDIT_CLAUDE_BIN"):
        return os.environ["AUDIT_CLAUDE_BIN"]
    base = os.path.expanduser("~/.vscode-server/extensions")
    if not os.path.isdir(base):
        return "claude"
    c = sorted((d for d in os.listdir(base) if d.startswith("anthropic.claude-code-")),
               key=lambda d: [int(x) for x in re.findall(r"\d+", d.split("claude-code-")[1])[:3]])
    return os.path.join(base, c[-1], "resources", "native-binary", "claude")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def last_json(text):
    """The last JSON object in the text (inside a ```json block or bare)."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    cands = blocks[::-1]
    i = text.rfind("{")
    while i >= 0 and len(cands) < 6:
        j = text.rfind("}")
        if j > i:
            cands.append(text[i:j + 1])
        i = text.rfind("{", 0, i)
    for c in cands:
        try:
            return json.loads(c)
        except Exception:
            continue
    return None


def run(workdir, prompt, model, log, resume=None, timeout=2400, retries=2):
    """One headless agent call. `log` = path prefix for the transcript (.jsonl) and stderr (.err)."""
    cmd = [claude_bin(), "-p", prompt, "--model", model, "--output-format", "stream-json", "--verbose",
           "--tools", "Read", "--allowedTools", "Read", "--system-prompt", SYSTEM, "--strict-mcp-config",
           "--setting-sources", "", "--settings", json.dumps(DENY)]
    if resume:
        cmd += ["--resume", resume]
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV}
    os.makedirs(os.path.dirname(log), exist_ok=True)
    out = None
    for attempt in range(retries + 1):
        t0 = time.time()
        tr = f"{log}.jsonl" if attempt == 0 else f"{log}.retry{attempt}.jsonl"
        try:
            with open(tr, "w") as fo, open(f"{log}.err", "a") as fe:
                subprocess.run(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, timeout=timeout)
        except subprocess.TimeoutExpired:
            out = dict(ok=False, error="timeout")
            continue
        res, reads, sid, denials = None, [], None, []
        for line in open(tr):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") == "system" and d.get("subtype") == "init":
                sid = d.get("session_id")
            if d.get("type") == "assistant":
                for c in d.get("message", {}).get("content", []):
                    if c.get("type") == "tool_use":
                        reads.append(dict(tool=c.get("name"), path=(c.get("input") or {}).get("file_path")))
            if d.get("type") == "result":
                res = d
        if res is None or res.get("is_error"):
            out = dict(ok=False, error=(res or {}).get("result", "no result event"), transcript=tr)
            time.sleep(20 * (attempt + 1))
            continue
        wd = os.path.realpath(workdir)
        bad = [r for r in reads if r["tool"] != "Read" or not r["path"] or
               not os.path.realpath(os.path.join(wd, r["path"])).startswith(wd + os.sep)]
        u = res.get("usage", {})
        out = dict(ok=True, text=res.get("result", ""), json=last_json(res.get("result", "")), session_id=sid or res.get("session_id"),
                   cost_usd=res.get("total_cost_usd"), turns=res.get("num_turns"), seconds=time.time() - t0, model=model,
                   models_used=list(res.get("modelUsage", {}).keys()),
                   tokens=dict(input=u.get("input_tokens", 0), cache_write=u.get("cache_creation_input_tokens", 0),
                               cache_read=u.get("cache_read_input_tokens", 0), output=u.get("output_tokens", 0)),
                   n_reads=len(reads), files_read=sorted({os.path.basename(r["path"]) for r in reads if r["path"]}),
                   outside_reads=bad, denials=res.get("permission_denials", []),
                   violation=bool(bad) or bool(res.get("permission_denials")), transcript=tr, prompt_sha256=sha(prompt))
        return out
    return out


def new_workdir(tag, label):
    d = os.path.join(WORK_ROOT, tag, f"{label}_{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}")
    os.makedirs(d)
    return d
