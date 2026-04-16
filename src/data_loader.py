"""
data_loader.py — Loads and queries all 5 data sources for the fraud detection pipeline.
Each function returns pre-filtered, context-relevant data for a given transaction/user.
"""
import csv
import json
import os
import math
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

# ─────────────────────────────────────────────
# Paths (relative to project root)
# ─────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "The Truman Show - train")

TRANSACTIONS_CSV  = os.path.join(DATA_DIR, "transactions.csv")
USERS_JSON        = os.path.join(DATA_DIR, "users.json")
LOCATIONS_JSON    = os.path.join(DATA_DIR, "locations.json")
MAILS_JSON        = os.path.join(DATA_DIR, "mails.json")
SMS_JSON          = os.path.join(DATA_DIR, "sms.json")

# ─────────────────────────────────────────────
# Loaders (cached at module-level for performance)
# ─────────────────────────────────────────────
_transactions: Optional[List[Dict]] = None
_users: Optional[List[Dict]] = None
_locations: Optional[List[Dict]] = None
_mails: Optional[List[Dict]] = None
_sms: Optional[List[Dict]] = None


def _load_transactions() -> List[Dict]:
    global _transactions
    if _transactions is None:
        with open(TRANSACTIONS_CSV, newline="", encoding="utf-8") as f:
            _transactions = list(csv.DictReader(f))
    return _transactions


def _load_users() -> List[Dict]:
    global _users
    if _users is None:
        with open(USERS_JSON, encoding="utf-8") as f:
            _users = json.load(f)
    return _users


def _load_locations() -> List[Dict]:
    global _locations
    if _locations is None:
        with open(LOCATIONS_JSON, encoding="utf-8") as f:
            _locations = json.load(f)
    return _locations


def _load_mails() -> List[Dict]:
    global _mails
    if _mails is None:
        with open(MAILS_JSON, encoding="utf-8") as f:
            _mails = json.load(f)
    return _mails


def _load_sms() -> List[Dict]:
    global _sms
    if _sms is None:
        with open(SMS_JSON, encoding="utf-8") as f:
            _sms = json.load(f)
    return _sms


# ─────────────────────────────────────────────
# Query helpers
# ─────────────────────────────────────────────

def get_transaction_by_id(transaction_id: str) -> Optional[Dict]:
    """Return a single transaction dict by its ID."""
    for tx in _load_transactions():
        if tx["transaction_id"] == transaction_id:
            return tx
    return None


def get_all_transactions() -> List[Dict]:
    """Return all transactions."""
    return _load_transactions()


def get_user_by_iban(iban: str) -> Optional[Dict]:
    """Lookup user profile by IBAN.  Returns the user dict or None."""
    for user in _load_users():
        if user.get("iban") == iban:
            return user
    return None


def get_user_by_biotag(biotag: str) -> Optional[Dict]:
    """
    Locate the user whose IBAN is embedded in the biotag.
    Biotag format: <PREFIX>-<CITY_CODE>-<HEX>-<CITY_CODE>-<DIGIT>
    We match by IBAN since users.json carries IBANs.
    This function resolves via the transactions table as a bridge.
    """
    for tx in _load_transactions():
        if tx.get("sender_id") == biotag:
            iban = tx.get("sender_iban")
            if iban:
                return get_user_by_iban(iban)
        if tx.get("recipient_id") == biotag:
            iban = tx.get("recipient_iban")
            if iban:
                return get_user_by_iban(iban)
    return None


def get_iban_for_user_id(user_id: str) -> Optional[str]:
    """
    Given a sender_id or recipient_id, find the associated IBAN.
    Looks at transactions where this ID appears as sender.
    """
    for tx in _load_transactions():
        if tx.get("sender_id") == user_id:
            return tx.get("sender_iban")
    return None


def get_user_for_transaction(tx: Dict) -> Optional[Dict]:
    """Given a transaction dict, return the sender's user profile."""
    sender_iban = tx.get("sender_iban")
    if sender_iban:
        user = get_user_by_iban(sender_iban)
        if user:
            return user
    # fallback: search by sender_id in biotag
    sender_id = tx.get("sender_id")
    if sender_id:
        return get_user_by_biotag(sender_id)
    return None


def get_biotag_for_iban(iban: str) -> Optional[str]:
    """Find the biotag (location tag) for a given IBAN from the locations table."""
    locations = _load_locations()
    # The biotag in locations.json corresponds to sender/recipient IDs in transactions
    ibans_to_ids = {}
    for tx in _load_transactions():
        if tx.get("sender_iban") == iban and tx.get("sender_id"):
            return tx.get("sender_id")
        if tx.get("recipient_iban") == iban and tx.get("recipient_id"):
            return tx.get("recipient_id")
    return None


def get_recent_locations(biotag: str, before_timestamp: str, days_back: int = 30) -> List[Dict]:
    """
    Return GPS pings for a given biotag in the window:
    [before_timestamp - days_back, before_timestamp].
    Sorted chronologically.
    """
    try:
        before_dt = datetime.fromisoformat(before_timestamp)
    except ValueError:
        before_dt = datetime.now()

    cutoff_dt = before_dt - timedelta(days=days_back)
    results = []

    for loc in _load_locations():
        if loc.get("biotag") != biotag:
            continue
        try:
            loc_dt = datetime.fromisoformat(loc["timestamp"])
        except (KeyError, ValueError):
            continue
        if cutoff_dt <= loc_dt <= before_dt:
            results.append(loc)

    results.sort(key=lambda x: x["timestamp"])
    return results


def get_all_locations_for_biotag(biotag: str) -> List[Dict]:
    """Return all GPS pings for a given biotag, sorted by timestamp."""
    results = [
        loc for loc in _load_locations() if loc.get("biotag") == biotag
    ]
    results.sort(key=lambda x: x.get("timestamp", ""))
    return results


def get_recent_comms(user: Dict, before_timestamp: str, days_back: int = 60) -> List[Dict]:
    """
    Return emails + SMS potentially received by the user before a given timestamp.
    We match by name (first_name or last_name) appearing in the message text.
    Returns a list of {'type': 'email'|'sms', 'content': str}.
    """
    try:
        before_dt = datetime.fromisoformat(before_timestamp)
    except ValueError:
        before_dt = datetime.now()

    cutoff_dt = before_dt - timedelta(days=days_back)
    first_name = (user.get("first_name") or "").lower()
    last_name  = (user.get("last_name") or "").lower()

    comms = []

    # Parse emails — filter by recipient name appearing in body
    for mail_obj in _load_mails():
        content = mail_obj.get("mail", "")
        content_lower = content.lower()
        if first_name not in content_lower and last_name not in content_lower:
            continue
        # Try to extract date from email headers
        mail_dt = None
        for line in content.split("\n"):
            if line.startswith("Date:"):
                date_str = line.replace("Date:", "").strip()
                for fmt in ["%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S"]:
                    try:
                        mail_dt = datetime.strptime(date_str[:len("Mon, 01 Jan 2087 00:00:00 +0000")], fmt)
                        break
                    except ValueError:
                        pass
                break
        if mail_dt:
            mail_naive = mail_dt.replace(tzinfo=None)
            if not (cutoff_dt <= mail_naive <= before_dt):
                continue
        comms.append({"type": "email", "content": content})

    # Parse SMS
    for sms_obj in _load_sms():
        content = sms_obj.get("sms", "")
        content_lower = content.lower()
        if first_name not in content_lower and last_name not in content_lower:
            continue
        # Extract date
        sms_dt = None
        for line in content.split("\n"):
            if line.startswith("Date:"):
                date_str = line.replace("Date:", "").strip()
                try:
                    sms_dt = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    pass
                break
        if sms_dt and not (cutoff_dt <= sms_dt <= before_dt):
            continue
        comms.append({"type": "sms", "content": content})

    return comms


def get_user_transaction_history(user_id: str, iban: str, exclude_tx_id: str) -> List[Dict]:
    """
    Return all transactions sent or received by the user (by iban or user_id),
    excluding the current transaction being evaluated.
    """
    history = []
    for tx in _load_transactions():
        if tx["transaction_id"] == exclude_tx_id:
            continue
        if tx.get("sender_id") == user_id or tx.get("sender_iban") == iban:
            history.append(tx)
        elif tx.get("recipient_id") == user_id or tx.get("recipient_iban") == iban:
            history.append(tx)
    return sorted(history, key=lambda x: x.get("timestamp", ""))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in km between two GPS coords."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return 2 * R * math.asin(math.sqrt(a))
