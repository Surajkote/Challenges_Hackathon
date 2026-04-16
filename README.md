# 🕵️ Reply Mirror — Multi-Agent Fraud Detection System

A LangGraph-powered multi-agent AI system for detecting financial fraud in the MirrorPay platform (year 2087).

## Architecture

```
START
  └─→ Data Gathering Node
        ├─→ Profiler Agent        (user behavioral baseline)
        ├─→ Geo-Spatial Agent     (impossible travel detection)
        ├─→ Communications Agent  (phishing / account compromise)
        └─→ Financial Sequencer   (amount vs. salary patterns)
              └─→ Chief Evaluator (final verdict)
                    └─→ END
```

## Setup

### 1. Activate the virtual environment

```bash
source venv/bin/activate
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with your actual keys:
# OPENROUTER_API_KEY  — Your OpenRouter key
# LANGFUSE_PUBLIC_KEY — Your Langfuse public key
# LANGFUSE_SECRET_KEY — Your Langfuse secret key
# LANGFUSE_HOST       — https://challenges.reply.com/langfuse
# TEAM_NAME           — Your team name
```

### 3. Run

```bash
# Evaluate ALL transactions and write output.txt
python main.py

# Evaluate a single transaction
python main.py --tx b54bb23c-6703-4d7b-8149-411205534ef9

# List all transaction IDs
python main.py --list

# Dry run (no LLM calls, just data loading)
python main.py --dry-run
```

## Output

The system writes two files:
- `output.txt` — Hackathon-required strict format: `<transaction_id>,<TRUE|FALSE>`
- `results_detailed.json` — Full analysis with all agent reports and confidence scores

## Key Fraud Signals Detected

The system looks for:
1. **Impossible Travel** — GPS pings showing user in two impossible locations simultaneously
2. **Phishing Compromise** — Typosquatted domains (`paypa1-secure.net`, `amaz0n-verify.com`) in comms
3. **Salary Anomalies** — Transaction amounts far exceeding monthly salary
4. **New Recipients** — Payments to unknown accounts with suspicious timing
5. **Payment Method Changes** — Unusual methods (PayPal for high-value txs) vs. normal bank transfers

## Project Structure

```
AiAgentHackathon/
├── The Truman Show - train/     # Raw datasets
│   ├── transactions.csv
│   ├── users.json
│   ├── locations.json
│   ├── mails.json
│   └── sms.json
├── src/
│   ├── __init__.py
│   ├── state.py          # LangGraph TypedDict state
│   ├── data_loader.py    # Data loading and querying utilities
│   ├── llm_utils.py      # LLM + Langfuse integration
│   ├── agents.py         # 5 specialist agent nodes
│   └── graph.py          # LangGraph StateGraph orchestration
├── main.py               # Entry point
├── requirements.txt
├── .env.example
├── output.txt            # Generated: final predictions
└── results_detailed.json # Generated: full analysis
```
