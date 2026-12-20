from bankops.business_tools import calculate_emi
from bankops.agents import classify_intent, extract_emi_inputs

def test_emi_zero_rate():
    assert calculate_emi(12000, 0, 12)["monthly_emi"] == 1000

def test_sensitive_routing():
    assert classify_intent("I see a suspicious transaction on my account")[0] == "suspicious_transaction"

def test_emi_extraction():
    assert extract_emi_inputs("EMI for 500000 at 10.5% for 36 months") == (500000.0, 10.5, 36)
