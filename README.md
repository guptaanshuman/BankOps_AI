# BankOps AI — Multi-Agent Banking Operations System

A capstone implementation aligned to the supplied problem statement. It includes intent classification/routing, ChromaDB-backed Agentic RAG, a structured EMI calculator, validation and human-review escalation, role-based responses, JSONL audit logging, and a Streamlit dashboard.

> **Important:** This is an educational prototype using mock knowledge documents. It is not a production banking system and must not be used to make credit, fraud, AML, KYC, or customer-account decisions. Replace the included mock documents with the course-provided approved dataset. Human review remains mandatory for sensitive cases.

## Project structure

- `BankOps_AI_Capstone.ipynb` — main walkthrough/orchestration notebook
- `app.py` — Streamlit dashboard
- `bankops/agents.py` — classifier, specialist routing, RAG, tool orchestration, validation/escalation, response generation
- `bankops/knowledge_base.py` — document loading, chunking, Azure embeddings, ChromaDB
- `bankops/business_tools.py` — deterministic EMI calculator
- `bankops/audit.py` — append-only JSONL audit log
- `build_kb.py` — indexes knowledge-base files
- `data/knowledge_base/` — clearly labeled mock starter data
- `architecture.png` and `architecture.mmd` — architecture diagram

## 1. Prerequisites

- Python 3.10–3.12 recommended
- An Azure OpenAI resource
- A chat deployment and an embedding deployment in that resource
- Visual Studio Code (or Jupyter) for the notebook

The deployment names are the **Azure deployment names**, not necessarily the underlying model names.

## 2. Setup

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and provide:
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT` (for example, `https://<resource-name>.openai.azure.com/`)
- `AZURE_OPENAI_API_VERSION`
- `AZURE_OPENAI_CHAT_DEPLOYMENT`
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`

Never commit `.env` or expose API keys in notebooks/screenshots.

## 3. Add the course dataset

Copy the course-provided policy PDFs, FAQs, loan SOPs, and card servicing guidelines into `data/knowledge_base/`. The starter loader currently reads `.txt` and `.md` files. For PDFs, convert/extract text or extend `load_documents()` using `pypdf` before indexing. Keep document title, source ID, and version in the text/metadata.

The included text files are mock examples so the app can be explored before the official dataset arrives. They are not bank policy.

## 4. Build the ChromaDB index

```bash
python build_kb.py
```

This creates/refreshes a persistent Chroma collection in `./chroma_db`. Azure embeddings are called during indexing. Re-run after adding or changing source documents.

## 5. Run the dashboard

```bash
streamlit run app.py
```

Try these scenarios:
1. `Estimate EMI for ₹500,000 at 10.5% for 36 months`
2. `I want to dispute an unrecognized card transaction`
3. `I see a suspicious transaction and think my account is compromised`
4. `What documents are needed for KYC refresh?`

Fraud/suspicious activity indicators are deliberately routed to human review. Do not test with real account numbers, card data, PINs, passwords, or OTPs.

## 6. Run the notebook

Open `BankOps_AI_Capstone.ipynb` in VS Code/Jupyter and run cells top-to-bottom after configuring `.env` and building the index. The notebook calls the same reusable modules as the Streamlit app.

## 7. Audit

Every processed request is appended to `logs/audit.jsonl`. Records include timestamp, request, audience, intent, agent path, retrieved source references, tool inputs/outputs, validation notes, escalation outcome, and final response. Apply appropriate retention, access control, encryption, and PII minimization before any real deployment.

## 8. Tests

```bash
pytest -q
```

## Design notes and limitations

- Classification uses Azure OpenAI when configured, with deterministic keyword fallback.
- Retrieval uses Azure OpenAI embeddings and ChromaDB. The application does not invent source references; evidence is displayed with source IDs and filenames.
- The EMI calculator is a deterministic structured tool. Its result is illustrative, not an offer or approval.
- Validation/escalation includes explicit safety rules for suspicious/fraud/AML signals and missing evidence. This is a teaching prototype, not a complete policy engine.
- The UI shows the pipeline/agent path, evidence, tool output, validation notes, escalation outcome, and audit record.
- Production readiness would require identity and access management, authenticated customer context, encryption, secrets management, PII redaction, policy versioning, monitoring, formal evaluations, adversarial testing, human queue integration, and compliance/security review.

## Submission checklist

- Source code and notebook
- Architecture diagram
- Project report (adapt the report outline in the notebook)
- Screenshots from the running dashboard and audit log
- Setup instructions and a shared Drive folder/link (create and share this yourself)
