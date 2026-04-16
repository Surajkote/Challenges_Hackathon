#!/usr/bin/env python3
"""
main.py — Entry point for the Reply Mirror Fraud Detection System.

Usage:
    python main.py                          # Evaluates ALL transactions
    python main.py --tx <transaction_id>   # Evaluates a single transaction
    python main.py --list                   # Lists all transaction IDs
    python main.py --dry-run               # Dry run (no LLM calls, shows data loading only)

Output:
    Writes results to output.txt — ONLY the IDs of fraudulent transactions, one per line.
    Format: <transaction_id>   (one fraud TX per line, no comma, no TRUE/FALSE)
"""
import sys
import os
import argparse
import json
import time
from typing import List, Dict

from dotenv import load_dotenv
load_dotenv()

from src.data_loader import get_all_transactions
from src.graph import get_compiled_graph
from src.llm_utils import generate_session_id

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "output.txt")
RESULTS_JSON = os.path.join(os.path.dirname(__file__), "results_detailed.json")


def evaluate_transaction(tx_id: str, session_id: str, verbose: bool = True) -> Dict:
    """Run the full LangGraph pipeline on a single transaction."""
    graph = get_compiled_graph()

    initial_state = {
        "transaction_id": tx_id,
        "user_id": "",
        "transaction_context": {},
        "user_baseline": "",
        "user_profile": {},
        "geo_context": [],
        "comms_context": [],
        "transaction_history": [],
        "agent_reports": {},
        "is_fraud": None,
        "fraud_confidence": None,
        "fraud_reasoning": "",
        "_session_id": session_id,
    }

    if verbose:
        print(f"\n{'═'*60}")
        print(f"  Evaluating: {tx_id}")
        print(f"  Session ID: {session_id}")
        print(f"{'═'*60}")

    try:
        result = graph.invoke(initial_state)
        is_fraud = result.get("is_fraud", False)
        confidence = result.get("fraud_confidence", 0.0)
        reasoning  = result.get("fraud_reasoning", "")

        if verbose:
            verdict = "🔴 FRAUD" if is_fraud else "🟢 LEGITIMATE"
            print(f"\n  Verdict: {verdict} (confidence: {confidence:.2f})")
            print(f"  Reasoning: {reasoning[:200]}")
            print()

        return {
            "transaction_id": tx_id,
            "is_fraud": is_fraud,
            "fraud_confidence": confidence,
            "fraud_reasoning": reasoning,
            "agent_reports": result.get("agent_reports", {}),
            "user_id": result.get("user_id", ""),
            "transaction_context": result.get("transaction_context", {}),
        }

    except Exception as e:
        print(f"  ❌ Error evaluating {tx_id}: {e}")
        return {
            "transaction_id": tx_id,
            "is_fraud": False,
            "fraud_confidence": 0.0,
            "fraud_reasoning": f"Evaluation error: {str(e)}",
            "agent_reports": {},
        }


def write_output(results: List[Dict], output_path: str = OUTPUT_FILE):
    """
    Write predictions in the required hackathon format.
    Output: ONLY the transaction IDs of FRAUDULENT transactions, one per line.
    Legitimate transactions are NOT listed.
    Example:
        4a92ab00-8a27-4623-ab1d-56ac85fcd6b0
        8830a720-ff34-4dce-a578-e5b8006b2976
    """
    fraud_ids = [r["transaction_id"] for r in results if r.get("is_fraud")]
    with open(output_path, "w") as f:
        for tx_id in fraud_ids:
            f.write(f"{tx_id}\n")
    print(f"\n✅ Output written to: {output_path}")
    print(f"   Fraud transactions flagged: {len(fraud_ids)}")
    if fraud_ids:
        for tx_id in fraud_ids:
            print(f"   → {tx_id}")


def write_detailed_results(results: List[Dict], path: str = RESULTS_JSON):
    """Write detailed JSON results for analysis."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"📊 Detailed results written to: {path}")


def print_summary(results: List[Dict]):
    """Print a summary table."""
    total     = len(results)
    frauds    = sum(1 for r in results if r.get("is_fraud"))
    legit     = total - frauds
    avg_conf  = sum(r.get("fraud_confidence", 0) for r in results) / total if total else 0

    print("\n" + "═"*60)
    print("  FRAUD DETECTION SUMMARY")
    print("─"*60)
    print(f"  Total transactions evaluated: {total}")
    print(f"  Flagged as FRAUD:             {frauds} ({100*frauds/total:.1f}%)")
    print(f"  Flagged as LEGITIMATE:        {legit} ({100*legit/total:.1f}%)")
    print(f"  Average confidence:           {avg_conf:.2f}")
    print("═"*60)

    if frauds > 0:
        print("\n  🔴 Fraudulent transactions:")
        for r in results:
            if r.get("is_fraud"):
                print(f"    • {r['transaction_id']} (conf: {r.get('fraud_confidence', '?'):.2f})")
                print(f"      {r.get('fraud_reasoning', '')[:120]}")


def main():
    parser = argparse.ArgumentParser(
        description="Reply Mirror Fraud Detection System — Multi-Agent LangGraph Pipeline"
    )
    parser.add_argument("--tx",       type=str, help="Evaluate a single transaction ID")
    parser.add_argument("--list",     action="store_true", help="List all transaction IDs")
    parser.add_argument("--dry-run",  action="store_true", help="Dry run (no LLM calls)")
    parser.add_argument("--output",   type=str, default=OUTPUT_FILE, help="Output file path")
    parser.add_argument("--verbose",  action="store_true", default=True, help="Verbose output")
    parser.add_argument("--delay",    type=float, default=1.0, help="Delay between transactions (seconds)")
    args = parser.parse_args()

    # Validate required env vars (skip for dry-run and list)
    if not args.dry_run and not args.list:
        missing = [k for k in ["OPENROUTER_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"]
                   if not os.getenv(k)]
        if missing:
            print(f"❌ Missing required environment variables: {missing}")
            print("   Please copy .env.example to .env and fill in your keys.")
            sys.exit(1)

    all_txs = get_all_transactions()

    if args.list:
        print(f"{'─'*60}")
        print(f"  All Transaction IDs ({len(all_txs)} total):")
        print(f"{'─'*60}")
        for tx in all_txs:
            print(f"  {tx['transaction_id']} | {tx['timestamp']} | {tx['amount']} | {tx['transaction_type']}")
        sys.exit(0)

    if args.dry_run:
        print("🔍 DRY RUN — Loading data only...")
        from src.data_loader import get_user_for_transaction, get_biotag_for_iban, get_recent_locations
        for tx in all_txs[:3]:
            user = get_user_for_transaction(tx)
            print(f"\n  TX: {tx['transaction_id']}")
            print(f"    Amount: {tx['amount']}, Type: {tx['transaction_type']}")
            print(f"    User: {user.get('first_name', 'Unknown') if user else 'Not found'}")
            biotag = tx.get("sender_id", "")
            locs = get_recent_locations(biotag, tx.get("timestamp", ""), 30)
            print(f"    GPS pings (last 30 days): {len(locs)}")
        print("\n✅ Dry run complete.")
        sys.exit(0)

    # Single transaction mode
    if args.tx:
        session_id = generate_session_id()
        result = evaluate_transaction(args.tx, session_id, verbose=True)
        results = [result]
    else:
        # Batch mode — evaluate all transactions
        print(f"\n🚀 Starting batch evaluation of {len(all_txs)} transactions...")
        print(f"   Session prefix: {os.getenv('TEAM_NAME', 'tutorial')}")

        results = []
        for i, tx in enumerate(all_txs):
            tx_id = tx["transaction_id"]
            session_id = generate_session_id()

            print(f"\n[{i+1}/{len(all_txs)}] {tx_id}", end=" ", flush=True)
            result = evaluate_transaction(tx_id, session_id, verbose=args.verbose)
            results.append(result)

            # Rate-limiting delay between API calls
            if i < len(all_txs) - 1:
                time.sleep(args.delay)

    # Write outputs
    write_output(results, args.output)
    write_detailed_results(results)
    print_summary(results)


if __name__ == "__main__":
    main()
