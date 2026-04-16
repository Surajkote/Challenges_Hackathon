"""
agents.py — Five specialist LangGraph nodes for the Reply Mirror Fraud Detection System.

Nodes:
  1. data_gathering_node      — Retrieves all context for a given transaction
  2. profiler_agent           — Builds user baseline and phishing susceptibility profile
  3. geo_spatial_agent        — Detects impossible travel and location-time mismatches
  4. communications_agent     — Scans emails/SMS for phishing signals, OTPs, account alerts
  5. financial_sequencer_agent — Checks transaction amount vs. salary/history patterns
  6. chief_evaluator_agent    — Final verdict synthesis: returns is_fraud (bool)
"""
from typing import Dict, Any
from src.state import FraudDetectionState
from src.data_loader import (
    get_transaction_by_id,
    get_user_for_transaction,
    get_recent_locations,
    get_all_locations_for_biotag,
    get_recent_comms,
    get_user_transaction_history,
    get_biotag_for_iban,
    haversine_km,
)
from src.llm_utils import run_llm_call
from datetime import datetime


# ══════════════════════════════════════════════
# 0. DATA GATHERING NODE
# ══════════════════════════════════════════════

def data_gathering_node(state: FraudDetectionState) -> FraudDetectionState:
    """
    START → Data Gathering.
    Loads and hydrates the state with all relevant context for the transaction.
    This is a deterministic, non-LLM step.
    """
    tx_id = state["transaction_id"]
    tx = get_transaction_by_id(tx_id)

    if tx is None:
        return {**state, "fraud_reasoning": f"Transaction {tx_id} not found in dataset."}

    user = get_user_for_transaction(tx)
    sender_iban = tx.get("sender_iban", "")
    sender_id   = tx.get("sender_id", "")
    timestamp   = tx.get("timestamp", "")

    # Resolve biotag — used for GPS lookups
    biotag = sender_id  # sender_id IS the biotag in this dataset

    # Pull GPS pings (last 60 days before the transaction)
    geo = get_recent_locations(biotag, timestamp, days_back=60)

    # Also grab full location history for statistical baseline
    all_locations = get_all_locations_for_biotag(biotag)

    # Pull comms context
    comms = []
    if user:
        comms = get_recent_comms(user, timestamp, days_back=90)

    # Pull historical transactions (exclude this one)
    history = get_user_transaction_history(sender_id, sender_iban, tx_id)

    return {
        **state,
        "user_id": sender_id,
        "transaction_context": dict(tx),
        "user_baseline": user.get("description", "") if user else "",
        "user_profile": {
            "first_name": user.get("first_name", "") if user else "",
            "last_name":  user.get("last_name", "") if user else "",
            "salary":     user.get("salary", 0) if user else 0,
            "job":        user.get("job", "") if user else "",
            "iban":       user.get("iban", "") if user else "",
            "residence":  user.get("residence", {}) if user else {},
            "birth_year": user.get("birth_year", 0) if user else 0,
        },
        "geo_context": geo,
        "comms_context": comms,
        "transaction_history": history,
        "agent_reports": {},
        "is_fraud": None,
        "fraud_confidence": None,
        "fraud_reasoning": "",
    }


# ══════════════════════════════════════════════
# 1. PROFILER AGENT
# ══════════════════════════════════════════════

def profiler_agent(state: FraudDetectionState) -> FraudDetectionState:
    """
    Reads the user's behavioral description and establishes a baseline:
    - Normal travel range, routine, payment method preferences
    - Susceptibility to phishing (mentioned in user desc)
    - Expected salary range and spending behavior
    """
    tx = state["transaction_context"]
    profile = state["user_profile"]
    baseline = state["user_baseline"]
    history = state["transaction_history"]
    session_id = state.get("_session_id", "default")

    # Build a summary of historical payment patterns
    methods_used = list(set(t.get("payment_method", "N/A") for t in history if t.get("payment_method")))
    past_amounts = [float(t["amount"]) for t in history if t.get("amount")]
    avg_amount = sum(past_amounts) / len(past_amounts) if past_amounts else 0
    max_amount = max(past_amounts) if past_amounts else 0

    prompt = f"""
You are a financial fraud detection AI analyzing a user's behavioral profile.

## User Profile
- Name: {profile.get("first_name")} {profile.get("last_name")}
- Job: {profile.get("job")}
- Annual Salary: {profile.get("salary")}
- Residence: {profile.get("residence", {}).get("city", "Unknown")}
- Description: {baseline[:1500]}

## Transaction History Summary
- Total past transactions: {len(history)}
- Average transaction amount: {avg_amount:.2f}
- Largest past transaction: {max_amount:.2f}
- Payment methods used historically: {methods_used}

## Current Transaction Under Review
- Amount: {tx.get("amount")}
- Type: {tx.get("transaction_type")}
- Payment Method: {tx.get("payment_method", "bank transfer")}
- Location: {tx.get("location", "N/A")}
- Description: {tx.get("description", "N/A")}
- Timestamp: {tx.get("timestamp")}
- Recipient: {tx.get("recipient_id")}

## Your Task
1. Establish the user's behavioral baseline (normal patterns).
2. Rate their phishing susceptibility (Low/Medium/High) based on the description.
3. Identify any anomalies vs. their baseline in the CURRENT transaction.
4. Output a concise profiler report with specific red flags or green flags.
Format: TEXT REPORT (3-5 paragraphs, be specific).
"""
    report = run_llm_call(session_id, prompt)
    reports = {**state.get("agent_reports", {}), "profiler": report}
    return {**state, "agent_reports": reports}


# ══════════════════════════════════════════════
# 2. GEO-SPATIAL AGENT
# ══════════════════════════════════════════════

def geo_spatial_agent(state: FraudDetectionState) -> FraudDetectionState:
    """
    Compares the transaction's location/timestamp against recent GPS pings.
    Flags:
    - Impossible travel (physically implausible displacement in time)
    - Transaction location mismatch vs. home city / recent pings
    - Unusual city or country appearance
    """
    tx = state["transaction_context"]
    geo = state["geo_context"]
    profile = state["user_profile"]
    session_id = state.get("_session_id", "default")

    tx_location = tx.get("location", "")
    tx_time_str = tx.get("timestamp", "")
    residence   = profile.get("residence", {})
    home_city   = residence.get("city", "")
    home_lat    = float(residence.get("lat", 0))
    home_lng    = float(residence.get("lng", 0))

    # Compute impossible-travel flag using last 3 GPS pings before the transaction
    impossible_travel_flags = []
    if tx_time_str:
        try:
            tx_dt = datetime.fromisoformat(tx_time_str)
        except:
            tx_dt = None

        # Find most recent location pings
        sorted_pings = sorted(geo, key=lambda x: x.get("timestamp", ""), reverse=True)
        prev_pings = sorted_pings[:5]  # last 5 pings

        for ping in prev_pings:
            try:
                ping_dt = datetime.fromisoformat(ping["timestamp"])
                hours_diff = abs((tx_dt - ping_dt).total_seconds() / 3600) if tx_dt else None
                ping_city  = ping.get("city", "Unknown")
                ping_lat   = float(ping.get("lat", 0))
                ping_lng   = float(ping.get("lng", 0))

                if ping_city.lower() != home_city.lower():
                    km = haversine_km(home_lat, home_lng, ping_lat, ping_lng)
                    flag = (
                        f"GPS ping at {ping['timestamp']} was {km:.0f} km from home "
                        f"({ping_city} vs {home_city})"
                    )
                    if hours_diff is not None:
                        max_speed_kmh = 900  # subsonic jet
                        if km / max((hours_diff, 0.1)) > max_speed_kmh:
                            flag += " — IMPOSSIBLE TRAVEL DETECTED"
                    impossible_travel_flags.append(flag)
            except Exception:
                continue

    # summarize distinct cities in recent geo_context
    cities_in_window = list(set(g.get("city", "?") for g in geo))
    non_home_cities  = [c for c in cities_in_window if c.lower() != home_city.lower()]

    geo_summary = "\n".join([
        f"  - {g['timestamp']} | {g.get('city', '?')} ({g.get('lat', '?')}, {g.get('lng', '?')})"
        for g in sorted(geo, key=lambda x: x.get("timestamp", ""))[-20:]
    ]) or "No recent GPS pings found."

    flags_text = "\n".join(impossible_travel_flags) if impossible_travel_flags else "None detected."

    prompt = f"""
You are a geo-spatial fraud analyst in the year 2087.

## User's Home City
{home_city} (lat={home_lat}, lng={home_lng})

## Current Transaction
- Location: {tx_location or "(no location info — bank transfer)"}
- Timestamp: {tx_time_str}
- Amount: {tx.get("amount")}
- Type: {tx.get("transaction_type")}

## Recent GPS Pings (last 60 days before transaction)
{geo_summary}

## Non-Home Cities Detected in Window
{non_home_cities}

## Pre-computed Impossible Travel Flags
{flags_text}

## Your Task
1. Assess whether this transaction is geographically plausible given the GPS history.
2. Flag any "impossible travel" (the user could not physically be in two places at once).
3. Check for unusual foreign locations that don't match the user's travel profile.
4. If the transaction has no location field (bank transfer), assess based on GPS pings alone.
5. Output a geo-spatial risk report with a risk level: LOW / MEDIUM / HIGH.
Be specific about distances, timestamps, and anomalies.
"""
    report = run_llm_call(session_id, prompt)
    reports = {**state.get("agent_reports", {}), "geo_spatial": report}
    return {**state, "agent_reports": reports}


# ══════════════════════════════════════════════
# 3. COMMUNICATIONS AGENT
# ══════════════════════════════════════════════

def communications_agent(state: FraudDetectionState) -> FraudDetectionState:
    """
    Scans emails and SMS prior to the transaction timestamp.
    Explicitly hunts for:
    - Phishing domains (paypa1, amaz0n, etc.)
    - Fake security alerts / account compromise messages
    - OTP requests
    - Suspicious sender domains
    - Social engineering campaigns linked to the transaction type/timing
    """
    tx = state["transaction_context"]
    comms = state["comms_context"]
    session_id = state.get("_session_id", "default")

    # Truncate to avoid token explosion — keep last 30 comms and limit per-comm
    MAX_COMMS = 30
    MAX_CHARS_PER_COMM = 600

    comms_text = ""
    for i, c in enumerate(comms[-MAX_COMMS:]):
        snippet = c["content"][:MAX_CHARS_PER_COMM].replace("\n", " ")
        comms_text += f"\n[{c['type'].upper()} {i+1}] {snippet}\n"

    if not comms_text.strip():
        comms_text = "No recent communications found for this user."

    prompt = f"""
You are a cybersecurity analyst investigating communications fraud in 2087.

## Current Transaction Under Review
- Transaction type: {tx.get("transaction_type")}
- Amount: {tx.get("amount")}
- Timestamp: {tx.get("timestamp")}
- Recipient: {tx.get("recipient_id")}
- Payment Method: {tx.get("payment_method", "bank transfer")}
- Location: {tx.get("location", "N/A")}

## Recent Communications (Emails + SMS before the transaction)
{comms_text}

## Your Analysis Goals
1. **Phishing Detection**: Look for typosquatted domains (e.g. paypa1-secure.net, amaz0n-verify.com, ub3r-verify.com, r1d3share-verify.com, deutschebank-secure2087.com). Flag ALL suspicious senders/links.
2. **Account Compromise Signals**: Were there "unusual login" or "verify now" messages from fake security services just before the transaction?
3. **OTP / Credential Harvesting**: Any SMS asking for codes, credentials, or urgent action?
4. **Social Engineering Context**: Did communications try to create urgency related to payment or account verification shortly before this transaction?
5. **Correlation with Transaction**: Is there a temporal link between suspicious comms and this transaction's timestamp?

Output a structured comms security report with:
- List of suspicious communications found (with brief reason why)
- Overall communications risk level: LOW / MEDIUM / HIGH / CRITICAL
- Whether communications suggest the account may be compromised
"""
    report = run_llm_call(session_id, prompt)
    reports = {**state.get("agent_reports", {}), "communications": report}
    return {**state, "agent_reports": reports}


# ══════════════════════════════════════════════
# 4. FINANCIAL SEQUENCER AGENT
# ══════════════════════════════════════════════

def financial_sequencer_agent(state: FraudDetectionState) -> FraudDetectionState:
    """
    Analyzes the transaction amount and category against:
    - The user's annual salary and income trajectory
    - Historical spending patterns (regularity, amounts, recipients)
    - Transaction type anomalies (e-commerce vs. normal pattern)
    - Round-number traps or amount clustering
    """
    tx = state["transaction_context"]
    profile = state["user_profile"]
    history = state["transaction_history"]
    session_id = state.get("_session_id", "default")

    salary    = profile.get("salary", 0)
    job       = profile.get("job", "")
    residence = profile.get("residence", {}).get("city", "Unknown")

    # Statistical analysis of history
    past_amounts = [float(t["amount"]) for t in history if t.get("amount")]
    avg  = sum(past_amounts) / len(past_amounts) if past_amounts else 0
    mx   = max(past_amounts) if past_amounts else 0
    mn   = min(past_amounts) if past_amounts else 0
    std  = (sum((x - avg)**2 for x in past_amounts) / len(past_amounts))**0.5 if past_amounts else 0

    # Identify recipient patterns
    past_recipients = [t.get("recipient_id", "") for t in history]
    known_recipients = list(set(r for r in past_recipients if r))

    # Transaction type distribution
    type_counts: Dict[str, int] = {}
    for t in history:
        ttype = t.get("transaction_type", "unknown")
        type_counts[ttype] = type_counts.get(ttype, 0) + 1

    # Recent transactions (last 10) for sequencing
    recent_txs = sorted(history, key=lambda x: x.get("timestamp", ""))[-10:]
    recent_summary = "\n".join([
        f"  {t['timestamp']} | {t['transaction_type']} | {t['amount']} → {t.get('recipient_id', '?')} | {t.get('description', '')}"
        for t in recent_txs
    ]) or "No recent transaction history."

    current_amount = float(tx.get("amount", 0))
    z_score = (current_amount - avg) / std if std > 0 else 0

    prompt = f"""
You are a financial intelligence analyst specializing in fraud pattern detection.

## User Financial Profile
- Job: {job}
- Annual Salary: {salary}
- City: {residence}
- Estimated monthly disposable income: ~{salary/12:.0f}

## Historical Transaction Statistics (excluding current)
- Total transactions: {len(history)}
- Average amount: {avg:.2f}
- Std deviation: {std:.2f}
- Min: {mn:.2f}, Max: {mx:.2f}
- Z-score of current amount: {z_score:.2f} (values >3 are statistically anomalous)
- Transaction type distribution: {type_counts}
- Known recipients: {known_recipients[:20]}

## Recent Transaction Sequence (last 10)
{recent_summary}

## Current Transaction Under Review
- Amount: {current_amount}
- Type: {tx.get("transaction_type")}
- Recipient: {tx.get("recipient_id")} ({"NEW recipient" if tx.get("recipient_id") not in known_recipients else "known recipient"})
- Payment Method: {tx.get("payment_method", "bank transfer")}
- Location: {tx.get("location", "N/A")}
- Timestamp: {tx.get("timestamp")}
- Description: {tx.get("description", "N/A")}

## Your Analysis
1. Is the transaction amount consistent with the user's salary and historical patterns?
2. Is the recipient new or previously unknown? Is the transaction type normal?
3. Is there any suspicious sequence (multiple rapid transactions, amounts just under thresholds)?
4. Does the payment method (e.g. PayPal for large amount vs. normal bank transfer) represent risk?
5. Calculate and comment on statistical anomaly of the amount.

Output a financial risk report with a risk level: LOW / MEDIUM / HIGH.
"""
    report = run_llm_call(session_id, prompt)
    reports = {**state.get("agent_reports", {}), "financial": report}
    return {**state, "agent_reports": reports}


# ══════════════════════════════════════════════
# 5. CHIEF EVALUATOR AGENT (Final Verdict)
# ══════════════════════════════════════════════

def chief_evaluator_agent(state: FraudDetectionState) -> FraudDetectionState:
    """
    Reads all four agent reports and synthesizes a definitive fraud verdict.
    Returns:
    - is_fraud: True | False
    - fraud_confidence: float (0.0 - 1.0)
    - fraud_reasoning: concise explanation
    """
    tx = state["transaction_context"]
    reports = state.get("agent_reports", {})
    profile = state["user_profile"]
    session_id = state.get("_session_id", "default")

    prompt = f"""
You are the Chief Fraud Evaluator for the MirrorPay system in 2087.
Your role is to synthesize reports from 4 specialist agents and deliver a final, definitive fraud verdict.
Be rigorous. Do NOT guess — base conclusions on evidence from the reports.

## Transaction Under Review
- ID: {tx.get("transaction_id")}
- Type: {tx.get("transaction_type")}
- Amount: {tx.get("amount")}
- Sender: {tx.get("sender_id")} (IBAN: {tx.get("sender_iban")})
- Recipient: {tx.get("recipient_id")}
- Payment Method: {tx.get("payment_method", "bank transfer")}
- Location: {tx.get("location", "N/A")}
- Timestamp: {tx.get("timestamp")}
- Description: {tx.get("description", "N/A")}

## User
- {profile.get("first_name")} {profile.get("last_name")}, {profile.get("job")}, salary {profile.get("salary")}

## Specialist Agent Reports

### PROFILER AGENT
{reports.get("profiler", "No report available.")}

### GEO-SPATIAL AGENT
{reports.get("geo_spatial", "No report available.")}

### COMMUNICATIONS AGENT
{reports.get("communications", "No report available.")}

### FINANCIAL SEQUENCER AGENT
{reports.get("financial", "No report available.")}

## Instructions
Carefully weigh all four reports. Consider:
- Whether multiple agents flagged the same concern (convergent evidence = higher risk)
- Whether a SINGLE strong signal (impossible travel, active phishing account compromise) alone warrants a fraud flag
- The salary/income context vs. transaction size
- The temporal proximity of phishing/compromise signals to the transaction

Your response MUST be in this EXACT format:
VERDICT: [TRUE/FALSE]
CONFIDENCE: [0.0-1.0]
REASONING: [2-4 sentence explanation of the key decisive factors]

Where TRUE = fraud detected, FALSE = legitimate transaction.
"""
    response = run_llm_call(session_id, prompt)

    # Parse structured response
    is_fraud = None
    confidence = 0.5
    reasoning = response

    for line in response.split("\n"):
        line_stripped = line.strip()
        if line_stripped.startswith("VERDICT:"):
            verdict_val = line_stripped.replace("VERDICT:", "").strip().upper()
            is_fraud = "TRUE" in verdict_val
        elif line_stripped.startswith("CONFIDENCE:"):
            try:
                confidence = float(line_stripped.replace("CONFIDENCE:", "").strip())
            except ValueError:
                confidence = 0.5
        elif line_stripped.startswith("REASONING:"):
            reasoning = line_stripped.replace("REASONING:", "").strip()

    if is_fraud is None:
        # Fallback parsing: look for TRUE/FALSE in the response
        upper_response = response.upper()
        if "VERDICT: TRUE" in upper_response or "IS FRAUD: TRUE" in upper_response:
            is_fraud = True
        elif "VERDICT: FALSE" in upper_response or "IS FRAUD: FALSE" in upper_response:
            is_fraud = False
        else:
            is_fraud = False  # default to not-fraud if unparseable

    return {
        **state,
        "is_fraud": is_fraud,
        "fraud_confidence": confidence,
        "fraud_reasoning": reasoning,
        "agent_reports": {
            **reports,
            "chief_evaluator": response,
        },
    }
