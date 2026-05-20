"""
Test the parser against the real recon session.

Run with:
    python -m tests.test_parser

Expected output: a structured printout of the recon session's turns,
tool calls, token counts, and timing.
"""

from pathlib import Path
from stub_receipts.parser import parse_session
from stub_receipts.pricing import cost_for_turn

# Path to your recon session JSONL.
# Update this to your actual session UUID if you re-run recon.
RECON_PATH = (
    Path.home()
    / ".claude"
    / "projects"
    / "C--Users-caden-wieties-stub-recon"
    / "2ab7b004-3d6d-4ee4-9591-e769f129cf68.jsonl"
)


def main() -> None:
    print(f"Parsing: {RECON_PATH}")
    print("=" * 70)

    session = parse_session(RECON_PATH)

    # Session-level summary.
    print(f"\nSession ID:    {session.session_id}")
    print(f"Project:       {session.project_name}")
    print(f"Branch:        {session.git_branch}")
    print(f"Model:         {session.model}")
    print(f"Started:       {session.started_at.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Ended:         {session.ended_at.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration:      {session.duration_seconds:.1f} seconds")
    print(f"Turns:         {len(session.turns)}")
    print(f"Total tokens:  in={session.total_input_tokens:,}  "
          f"out={session.total_output_tokens:,}  "
          f"cache_read={session.total_cache_read_tokens:,}  "
          f"cache_create={session.total_cache_creation_tokens:,}")

    # Calculate full session cost.
    total_cost = sum(
        cost_for_turn(
            session.model,
            t.input_tokens,
            t.output_tokens,
            t.cache_read_tokens,
            t.cache_creation_tokens,
        )
        for t in session.turns
    )
    print(f"Total cost:    ${total_cost:.4f}")

    # Per-turn breakdown.
    for turn in session.turns:
        print("\n" + "-" * 70)
        print(f"Turn {turn.number}")
        print(f"  Prompt:      {turn.prompt[:80]}{'...' if len(turn.prompt) > 80 else ''}")
        duration = (
            (turn.ended_at - turn.started_at).total_seconds()
            if turn.ended_at and turn.started_at
            else 0
        )
        print(f"  Duration:    {duration:.1f}s")
        print(f"  Tokens:      in={turn.input_tokens:,}  out={turn.output_tokens:,}  "
              f"cache_read={turn.cache_read_tokens:,}")
        print(f"  Tool calls:  {len(turn.tool_calls)}")
        for tc in turn.tool_calls:
            args_preview = str(tc.arguments)[:60]
            print(f"    - {tc.name}({args_preview}{'...' if len(str(tc.arguments)) > 60 else ''})")
        if turn.response_text:
            preview = turn.response_text.replace("\n", " ")[:100]
            print(f"  Response:    {preview}{'...' if len(turn.response_text) > 100 else ''}")


if __name__ == "__main__":
    main()