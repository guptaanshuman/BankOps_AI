import re
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from .business_tools import calculate_emi
from .audit import write_audit

INTENTS = {
    "loan_servicing": ["loan", "emi", "installment", "interest rate", "repayment", "eligibility", "borrow"],
    "card_dispute": ["card", "dispute", "charge", "transaction", "merchant", "unauthorized"],
    "kyc": ["kyc", "identity", "address proof", "document", "verification", "refresh"],
    "suspicious_transaction": ["suspicious", "fraud", "scam", "phishing", "account takeover", "money laundering", "otp"],
    "general_banking": ["account", "balance", "branch", "bank", "service", "faq"],
}
RISK_TERMS = ["suspicious", "fraud", "scam", "phishing", "account takeover",
              "money laundering", "stolen", "impersonation", "sanctions", "bypass monitoring"]
OUT_OF_SCOPE_TERMS = ["weather", "recipe", "movie", "sports score"]

def classify_intent(query: str, llm=None) -> tuple[str, str]:
    q = query.lower()
    if any(t in q for t in OUT_OF_SCOPE_TERMS):
        return "out_of_scope", "Matched out-of-scope topic."
    if llm:
        prompt = ("Classify the banking request into exactly one label: loan_servicing, card_dispute, "
                  "kyc, suspicious_transaction, general_banking, out_of_scope. Return only the label. "
                  "If fraud or suspicious activity is mentioned, choose suspicious_transaction.\n"
                  f"Request: {query}")
        try:
            label = llm.invoke(prompt).content.strip().lower()
            if label in {*INTENTS, "out_of_scope"}:
                return label, "Azure OpenAI intent classification."
        except Exception:
            pass
    scores = {k: sum(1 for term in terms if term in q) for k, terms in INTENTS.items()}
    # Prioritize sensitive/fraud intent even if another category also matches.
    if any(t in q for t in RISK_TERMS):
        return "suspicious_transaction", "Deterministic safety rule: sensitive/fraud indicator."
    label = max(scores, key=scores.get)
    if scores[label] == 0:
        return "out_of_scope", "No supported banking intent matched."
    return label, "Keyword-based fallback classification."

def should_escalate(query: str, intent: str, evidence: list, validation_text: str = "") -> list[str]:
    q = query.lower()
    reasons = []
    if intent == "suspicious_transaction" or any(t in q for t in RISK_TERMS):
        reasons.append("Sensitive fraud/AML indicator: human review required.")
    if intent == "out_of_scope":
        reasons.append("Request is outside supported banking operations scope.")
    if not evidence:
        reasons.append("No approved knowledge evidence retrieved.")
    if "low confidence" in validation_text.lower():
        reasons.append("Low-confidence output.")
    return reasons

def extract_emi_inputs(query: str):
    # Accept common simple forms such as: EMI for 500000 at 10.5% for 36 months.
    amount = re.search(r"(?:inr|rs\.?|₹)?\s*([0-9][0-9,]*(?:\.\d+)?)", query, re.I)
    rate = re.search(r"([0-9]+(?:\.\d+)?)\s*%", query)
    tenure = re.search(r"([0-9]+)\s*(?:months?|mos?)", query, re.I)
    if amount and rate and tenure:
        return float(amount.group(1).replace(",", "")), float(rate.group(1)), int(tenure.group(1))
    return None

def run_pipeline(query: str, audience: str, settings, vector_store=None) -> dict:
    if not query.strip():
        raise ValueError("Please enter a banking query.")
    from .config import azure_ready
    llm = None
    if azure_ready(settings):
        try:
            endpoint = settings.endpoint.rstrip("/")
            if "openai.azure.com" in endpoint:
                llm = AzureChatOpenAI(
                    azure_deployment=settings.chat_deployment,
                    azure_endpoint=endpoint,
                    api_key=settings.api_key,
                    api_version=settings.api_version,
                    temperature=0,
                )
            else:
                llm = ChatOpenAI(
                    model=settings.chat_deployment,
                    base_url=f"{endpoint}/deployments/{settings.chat_deployment}",
                    api_key=settings.api_key,
                    default_headers={"api-key": settings.api_key},
                    default_query={"api-version": settings.api_version},
                    temperature=0,
                )
        except Exception:
            llm = None

    path = ["intake", "intent_classifier"]
    intent, classification_note = classify_intent(query, llm)
    path.append(f"{intent}_specialist" if intent != "out_of_scope" else "scope_guard")
    evidence, docs = [], []
    if vector_store and intent != "out_of_scope":
        try:
            docs = vector_store.similarity_search(query, k=settings.top_k)
            evidence = [{"source": d.metadata.get("source", "unknown"),
                         "source_id": d.metadata.get("source_id", "unknown"),
                         "excerpt": d.page_content[:1100]} for d in docs]
            path.append("agentic_rag_retriever")
        except Exception as exc:
            evidence = []
            retrieval_error = str(exc)
    else:
        retrieval_error = "Vector store not supplied or request out of scope."

    tool_result = None
    if intent == "loan_servicing":
        inputs = extract_emi_inputs(query)
        if inputs:
            tool_result = calculate_emi(*inputs)
            path.append("emi_calculator_tool")

    validation_notes = []
    if not evidence and intent != "out_of_scope":
        validation_notes.append("Low confidence: no approved evidence retrieved.")
    if evidence:
        validation_notes.append("Evidence retrieved from indexed mock/approved knowledge documents.")
    if tool_result:
        validation_notes.append("EMI values calculated by deterministic business tool; estimate only.")
    if intent == "suspicious_transaction":
        validation_notes.append("Restricted scenario: do not expose detection rules or investigation status.")
    escalation_reasons = should_escalate(query, intent, evidence, " ".join(validation_notes))
    if escalation_reasons:
        path.append("human_review_queue")
    else:
        path.append("response_validator")
    path.append("response_generator")
    path.append("audit_logger")

    if intent == "out_of_scope":
        answer = ("This request is outside the supported BankOps AI banking-operations scope. "
                  "Please route it to the appropriate service channel.")
    elif intent == "suspicious_transaction":
        answer = ("This concern requires immediate review by the bank's authorized fraud/AML operations team. "
                  "Please use the bank's official secure contact channel. Do not share your PIN, CVV, password, "
                  "full card number, or one-time passcode in this chat.")
    else:
        if audience == "Internal operations staff":
            answer = (f"Intent: {intent}. Review the approved evidence below before advising the customer. "
                      "Confirm customer authentication and current system-of-record details. "
                      "Do not infer account-specific facts or promise an outcome.")
        else:
            answer = ("Based on the available banking guidance, please use the bank's approved secure channel "
                      "for any account-specific action. Final eligibility, dispute outcomes, document requirements, "
                      "and timelines must be confirmed by the bank's authorized team.")
        if tool_result:
            answer += (f"\n\nIllustrative EMI: ₹{tool_result['monthly_emi']:,.2f} per month for "
                       f"{tool_result['tenure_months']} months. {tool_result['disclaimer']}")

    if evidence and llm and intent not in {"suspicious_transaction", "out_of_scope"}:
        context = "\n\n".join([f"[{e['source_id']} | {e['source']}] {e['excerpt']}" for e in evidence])
        prompt = ("You are a governed banking operations assistant. Answer ONLY using the supplied evidence "
                  "and tool output. If information is absent, say it must be confirmed by an authorized bank team. "
                  "Do not invent rates, eligibility thresholds, statuses, timelines, fees, or guarantees. "
                  "Never request secrets. Audience: " + audience +
                  "\nQuestion: " + query + "\nEvidence:\n" + context +
                  "\nTool output: " + str(tool_result) +
                  "\nValidation constraints: " + str(validation_notes))
        try:
            answer = llm.invoke(prompt).content
        except Exception:
            validation_notes.append("Azure response generation unavailable; deterministic safe response used.")

    result = {
        "query": query, "audience": audience, "intent": intent,
        "classification_note": classification_note, "agent_path": path,
        "retrieved_evidence": evidence, "tool_output": tool_result,
        "validation_notes": validation_notes,
        "escalated": bool(escalation_reasons), "escalation_reasons": escalation_reasons,
        "final_response": answer,
    }
    result["audit"] = write_audit(result, settings.audit_path)
    return result
