import sys


def prompt_user(question: str) -> str:
    try:
        answer = input(f"{question} > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[quit]")
        return "quit"
    if answer.lower() in ("quit", "q"):
        return "quit"
    if answer.lower() in ("skip", "s", ""):
        return "skip"
    return answer
