import streamlit as st
import pandas as pd
from bankops.config import load_settings, azure_ready
from bankops.knowledge_base import open_vector_store
from bankops.agents import run_pipeline
from bankops.audit import read_audit

st.set_page_config(page_title="BankOps AI", page_icon="🏦", layout="wide")
st.title("🏦 BankOps AI — Multi-Agent Banking Operations")
st.caption("Governed, evidence-grounded assistance. Training/demo implementation; not for live banking decisions.")

settings = load_settings()
@st.cache_resource
def get_store():
    if not azure_ready(settings):
        return None
    try:
        return open_vector_store(settings)
    except Exception as e:
        st.warning(f"Could not open ChromaDB: {e}")
        return None

store = get_store()
if not azure_ready(settings):
    st.warning("Azure OpenAI is not fully configured. Add credentials/deployment names to .env, then run build_kb.py.")
elif store is None:
    st.info("Knowledge store is not available. Run: python build_kb.py")

with st.sidebar:
    st.subheader("Request context")
    audience = st.selectbox("Response audience", ["Customer-facing representative", "Internal operations staff"])
    st.markdown("**Pipeline**")
    st.write("Intake → Classifier → Specialist → RAG/Tool → Validator → Response → Audit")
    st.caption("Fraud/AML indicators are routed to human review.")

query = st.text_area("Enter a banking request", height=120,
                     placeholder="Example: Estimate EMI for ₹500,000 at 10.5% for 36 months")
if st.button("Process request", type="primary", use_container_width=True):
    try:
        result = run_pipeline(query, audience, settings, store)
        st.session_state["last_result"] = result
    except Exception as e:
        st.error(f"Processing failed: {e}")

result = st.session_state.get("last_result")
if result:
    if result["escalated"]:
        st.error("Human review required")
        for reason in result["escalation_reasons"]:
            st.write(f"• {reason}")
    else:
        st.success("Processed — no escalation trigger detected")
    st.subheader("Final response")
    st.write(result["final_response"])
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Intent and agent path")
        st.write(f"**Intent:** {result['intent']}")
        st.write(" → ".join(result["agent_path"]))
        st.caption(result["classification_note"])
    with c2:
        st.subheader("Structured tool output")
        st.json(result["tool_output"] or {"message": "No structured tool was required for this query."})
    st.subheader("Retrieved evidence")
    if result["retrieved_evidence"]:
        for item in result["retrieved_evidence"]:
            with st.expander(f"{item['source_id']} — {item['source']}"):
                st.write(item["excerpt"])
    else:
        st.info("No evidence was retrieved. Treat the response as limited and escalate where appropriate.")
    st.subheader("Validation notes")
    for note in result["validation_notes"]:
        st.write(f"• {note}")
    st.subheader("Audit record")
    st.json({k:v for k,v in result["audit"].items() if k not in {"retrieved_evidence"}})

st.divider()
st.subheader("Recent audit log")
audit_rows = read_audit(settings.audit_path, limit=50)
if audit_rows:
    st.dataframe(pd.DataFrame([{
        "timestamp_utc": r.get("timestamp_utc"), "audit_id": r.get("audit_id"),
        "intent": r.get("intent"), "escalated": r.get("escalated"),
        "query": r.get("query", "")[:100]
    } for r in audit_rows]), use_container_width=True)
else:
    st.caption("No audit records yet.")
