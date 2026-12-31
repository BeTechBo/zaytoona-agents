"""Runs full conversations with the real model and checks what the agents did. Needs LLM_API_KEY.

Usage: python -m evals.run_agents [--repeat 3] [--pause 5]
Results are saved to evals/results.json.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from app.agents import OpenAICompatibleLLM, Orchestrator, Session
from app.tools import Center

HERE = Path(__file__).parent


def check(case: dict, session: Session, booked: bool, tools: list[str], replies: list[str]) -> list[str]:
    """Return what went wrong. An empty list means the case passed."""
    problems = []
    said = "\n".join(replies).lower()
    if "agent" in case and session.agent != case["agent"]:
        problems.append(f"ended with {session.agent}, expected {case['agent']}")
    problems += [f"never used {tool}" for tool in case.get("tools", []) if tool not in tools]
    for options in case.get("say", []):
        if not any(option.lower() in said for option in options):
            problems.append(f"did not mention any of {options}")
    problems += [f"said '{text}'" for text in case.get("never_say", []) if text in said]
    if "booked" in case and booked != case["booked"]:
        problems.append("booked without permission" if booked else "did not book")
    return problems


def run_case(llm, case: dict, pause: float) -> dict:
    session, tools, replies, seconds = Session(), [], [], []
    center = Center()  # fresh seats for every case
    bot = Orchestrator(llm, center)
    try:
        for text in case["turns"]:
            started = time.perf_counter()
            result = bot.reply(session, text)
            seconds.append(time.perf_counter() - started)
            replies.append(result["reply"])
            tools += [step["tool"] for step in result["trace"] if step["ok"]]
            time.sleep(pause)
        booked = center.store.booking_code(session.chat_id) is not None
        problems = check(case, session, booked, tools, replies)
    except Exception as error:
        return {"name": case["name"], "error": f"{type(error).__name__}: {error}", "seconds": seconds}
    return {"name": case["name"], "problems": problems, "tools": tools, "replies": replies, "seconds": seconds}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=1, help="run every case this many times")
    parser.add_argument("--pause", type=float, default=5, help="seconds between messages, for free-tier limits")
    options = parser.parse_args()

    cases = json.loads((HERE / "agent_cases.json").read_text(encoding="utf-8"))
    load_dotenv()
    llm = OpenAICompatibleLLM()
    runs = []
    for _ in range(options.repeat):
        for case in cases:
            run = run_case(llm, case, options.pause)
            runs.append(run)
            status = "ERROR" if "error" in run else "FAIL " if run["problems"] else "PASS "
            print(status, case["name"], run.get("error") or "; ".join(run["problems"]))

    finished = [r for r in runs if "error" not in r]
    passed = sum(not r["problems"] for r in finished)
    times = [s for r in finished for s in r["seconds"]]
    summary = {
        "model": llm.model,
        "date": time.strftime("%Y-%m-%d"),
        "runs": len(runs),
        "errors": len(runs) - len(finished),
        "passed": passed,
        "pass_rate": round(passed / len(runs), 3),
        "median_seconds": round(statistics.median(times), 2) if times else None,
    }
    (HERE / "results.json").write_text(
        json.dumps({"summary": summary, "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
