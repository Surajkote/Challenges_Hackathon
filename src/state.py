"""
LangGraph State definition for the Reply Mirror Fraud Detection System.
The TypedDict flows through all agents, accumulating evidence and verdicts.
"""
from typing import TypedDict, Dict, List, Any, Optional


class FraudDetectionState(TypedDict):
    """Global state shared across all LangGraph nodes."""

    # Core transaction identifiers
    transaction_id: str
    user_id: str           # Maps to biotag/iban in the data

    # Transaction raw context
    transaction_context: Dict[str, Any]  # amount, timestamp, location, method, etc.

    # User profile baseline from users.json
    user_baseline: str     # Rich behavioral description text

    # User demographics (salary, job, etc.)
    user_profile: Dict[str, Any]

    # Recent GPS pings from locations.json
    geo_context: List[Dict[str, Any]]

    # Recent emails & SMS from mails.json + sms.json
    comms_context: List[Dict[str, Any]]

    # Historical transactions for the same user
    transaction_history: List[Dict[str, Any]]

    # Populated by each specialist agent
    agent_reports: Dict[str, str]

    # Final unified verdict from Chief Evaluator
    is_fraud: Optional[bool]

    # Confidence score (0.0 - 1.0)
    fraud_confidence: Optional[float]

    # Reasoning summary
    fraud_reasoning: str
