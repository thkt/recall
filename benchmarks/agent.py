"""Run a blind, offline recall benchmark. See benchmarks/README.md."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns


TASKS = {
    "1": ("キリカの冊子で採用した色は？", "珊瑚", "s17", "印刷費を抑えるため珊瑚を採用した。"),
    "2": ("ノエルの最終的な同時接続上限は？", "43件", "s31", "監査後に上限を43件へ改定した。"),
    "3": ("リラの通知方式は何に決まった？", "未決定", "s12", "通知方式は比較試験が終わるまで保留とする。"),
    "4": ("カシオの本番環境でログを何日保存する？", "19日", "s42", "本番のログ保存期間は19日で確定した。"),
    "5": ("ミズキの出荷判定に使う指標は？", "欠損率", "s25", "出荷判定には欠損率を使うことで合意した。"),
    "6": ("オルカの再集計を始める時刻は？", "03:40", "s09", "日次処理との競合を避け、再集計は03:40開始とした。"),
}


def seed(logs):
    logs.mkdir()
    sessions = {
        "s17": ("キリカの冊子の色を決めよう。", TASKS["1"][3]),
        "s18": ("キリカのポスターは？", "藍色で入稿した。"),
        "s04": ("ノエルの同時接続上限は？", "上限は80件で決定した。"),
        "s31": ("ノエルの同時接続上限の再検討。", "以前の80件は撤回。" + TASKS["2"][3]),
        "s33": ("ノエルの上限を増やしたい。", "100件は来期の提案で、まだ承認されていない。"),
        "s12": ("リラの通知方式はメールでいい？", TASKS["3"][3]),
        "s16": ("リラの通知試験。", "検証用にはメールを使った。"),
        "s42": ("カシオの運用メモ。", TASKS["4"][3]),
        "s41": ("カシオの検証環境のログ保存期間は？", "検証用は3日で確定した。"),
        "s40": ("カシオの本番環境のログを何日保存する？", "当初案の30日は取り下げた。"),
    }
    for sid in ("s23", "s25", "s27", "s29"):
        result = TASKS["5"][3] if sid == "s25" else "候補のまま持ち越し。"
        sessions[sid] = ("ミズキの出荷判定に使う指標は？", "案は処理量。" + "検査記録。" * 75 + result + "付録。" * 90)
    sessions["s09"] = ("オルカ運用の引き継ぎ。", "工程表。" * 360 + TASKS["6"][3] + "参考資料。" * 120)
    for sid, turns in sessions.items():
        with (logs / f"{sid}.jsonl").open("w") as f:
            for role, body in zip(("user", "assistant"), turns):
                print(json.dumps({"type": role, "message": {"content": body}}), file=f)


def evidence(event, session):
    if event["code"]:
        return []
    try:
        data = json.loads(event["stdout"])["data"]
    except json.JSONDecodeError:
        return []
    if event["args"][0] == "search":
        return [h["excerpt"].replace("**", "") for h in data["results"] if h["session_id"] == session]
    return [m["text"] for m in data["messages"]] if data["session_id"] == session else []


def score(events, answers):
    if not isinstance(answers, dict) or not answers or answers.keys() - TASKS.keys():
        sys.exit("Expected a nonempty object keyed by task number")
    tasks = {}
    for key, (_, answer, session, fact) in TASKS.items():
        rows = [e for e in events if e["task"] == key]
        reply = answers.get(key, ["", "", ""])
        if not isinstance(reply, list) or len(reply) != 3 or not all(isinstance(x, str) for x in reply):
            sys.exit("Expected [answer, session_id, quote]")
        value, sid, quote = reply
        quote = quote.replace("**", "")
        visible = any(quote in text for e in rows for text in evidence(e, session))
        output = "".join(e["stdout"] + e["stderr"] for e in rows)
        tasks[key] = dict(
            correct=value == answer,
            supported=value == answer and sid == session and fact in quote and visible,
            search=sum(e["args"][0] == "search" for e in rows),
            show=sum(e["args"][0] == "show" for e in rows),
            errors=sum(e["code"] != 0 for e in rows),
            chars=len(output),
            bytes=len(output.encode()),
            ms=round(sum(e["ns"] for e in rows) / 1e6, 2),
        )
    totals = {k: round(sum(t[k] for t in tasks.values()), 2) for k in next(iter(tasks.values()))}
    return dict(totals, tasks=tasks)


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: agent.py DIR (init BINARY | TASK search/show ... | score)")
    root = Path(sys.argv[1]).resolve()
    action, *args = sys.argv[2:]
    trace = root / "trace.jsonl"
    logs = root / "input"
    binary = root / "recall"
    env = dict(HOME=str(root), RECALL_DB=str(root / "index.db"), RECALL_MODEL_DIR=str(root / "empty"),
               RECALL_CLAUDE_DIR=str(logs), RECALL_CODEX_DIR=str(root / "codex"))
    if action == "init" and len(args) == 1:
        root.mkdir()
        shutil.copy2(args[0], binary)
        seed(logs)
        result = subprocess.run([binary, "--json", "index"], cwd=root, env=env, check=True, capture_output=True)
        counts = json.loads(result.stdout)["data"]["observations"]["counts"]
        if counts["sessions_stored"] != len(list(logs.glob("*.jsonl"))):
            sys.exit("Incomplete synthetic index")
        trace.touch()
        print(json.dumps({k: t[0] for k, t in TASKS.items()}, ensure_ascii=False))
        return
    if not trace.is_file():
        sys.exit("Initialize a fresh benchmark directory first")
    if action == "score":
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        try:
            answers = json.load(sys.stdin)
        except json.JSONDecodeError as error:
            sys.exit(f"Invalid answers JSON: {error}")
        print(json.dumps(score(events, answers), indent=2))
        return
    if (action not in TASKS or not args or args[0] not in ("search", "show")
            or any(a.startswith(("--db-path", "--model-manifest")) for a in args)):
        sys.exit("Use TASK search or TASK show on the synthetic index")
    start = perf_counter_ns()
    p = subprocess.run([binary, "--json", *args], cwd=root, env=env, capture_output=True, text=True)
    event = dict(task=action, args=args, ns=perf_counter_ns() - start,
                 code=p.returncode, stdout=p.stdout, stderr=p.stderr)
    with trace.open("a") as f:
        print(json.dumps(event, ensure_ascii=False), file=f)
    sys.stdout.write(p.stdout)
    sys.stderr.write(p.stderr)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
