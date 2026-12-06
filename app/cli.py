"""Command-line chat for the Student Performance Advisor."""
import sys
from pathlib import Path

# Let Python find the "agent" and "tools" packages when running: python app/cli.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()  # read GOOGLE_API_KEY, NEO4J_* from .env

from agent.run import run_agent
from tools.graph_tool import close_driver


def print_log(log: list) -> None:
    """Show one short line per tool call."""
    if not log:
        print("  (no tools used)")
        return
    for step in log:
        output = step.get("tool_output")
        status = output.get("status", "?") if isinstance(output, dict) else "?"
        print(f"  [{step.get('iteration')}] {step.get('action')} -> {status}")


def main() -> None:
    print("Student Performance Advisor. Type 'exit' to quit.\n")
    history = None  # empty at first, then updated after every answer
    try:
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C: quit quietly
                print()
                break
            if not question:
                continue
            if question.lower() == "exit":
                break
            try:
                result = run_agent(question, history)
            except Exception as error:  # e.g. bad API key, AuraDB paused, no internet
                print(f"\nError: {error}\n")
                continue
            history = result["history"]  # pass it back so the agent remembers the chat
            print(f"\nAdvisor: {result['answer']}\n")
            print(f"Iterations: {result['iterations']}")
            print_log(result["log"])
            print()
    finally:
        close_driver()  # always close the Neo4j connection on exit
        print("Goodbye!")


if __name__ == "__main__":
    main()