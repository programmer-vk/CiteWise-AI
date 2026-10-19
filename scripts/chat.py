"""Chat with the documents from the terminal.

    python -m scripts.chat                                   # interactive, new conversation
    python -m scripts.chat --thread <id>                     # continue a conversation
    python -m scripts.chat --ask "Q1" --ask "follow-up"      # scripted turns in one conversation
    python -m scripts.chat --list                            # list saved conversations
"""

import argparse
import sys

from src.chat.nodes import location
from src.chat.service import ChatService


def print_sources(sources: list[dict]) -> None:
    for s in sources:
        if s["kind"] == "web":
            print(f"   [{s['tag']}] (web) {s['title']} - {s['url']}")
        else:
            where = ", ".join(x for x in (s.get("source_path", ""), location(s)) if x)
            print(f"   [{s['tag']}] {s.get('context', '')} ({where})")


def turn(service: ChatService, thread_id: str, text: str, allow_web: bool) -> None:
    print(f"\nYou: {text}")
    started = False
    for event in service.ask(thread_id, text, allow_web=allow_web):
        if event.kind == "status":
            print(f"   ... {event.text}")
        elif event.kind == "token":
            if not started:
                print("\nAssistant: ", end="")
                started = True
            print(event.text, end="", flush=True)
        elif event.kind == "error":
            print(f"\n[error] {event.text}")
        elif event.kind == "done":
            if not started:  # refusals are fixed replies, not streamed
                print(f"\nAssistant: {event.text}", end="")
            print()
            if event.data["sources"]:
                print("Sources:")
                print_sources(event.data["sources"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--thread", help="conversation id to continue")
    parser.add_argument("--ask", action="append", help="question to ask (repeatable); skips interactive mode")
    parser.add_argument("--no-web", action="store_true", help="never use web search")
    parser.add_argument("--list", action="store_true", help="list saved conversations")
    args = parser.parse_args()

    service = ChatService()
    if args.list:
        for c in service.list_conversations():
            print(f"{c.thread_id}  {c.updated_at}  {c.message_count:>3} msgs  {c.title}")
        return 0

    thread_id = args.thread or service.new_thread_id()
    print(f"Conversation: {thread_id}")
    if args.thread:
        for t in service.history(thread_id):
            print(f"{'You' if t['role'] == 'user' else 'Assistant'}: {t['content'][:200]}")

    if args.ask:
        for question in args.ask:
            turn(service, thread_id, question, not args.no_web)
        return 0

    print("Type a question (empty line to quit).")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        turn(service, thread_id, text, not args.no_web)
    return 0


if __name__ == "__main__":
    sys.exit(main())
