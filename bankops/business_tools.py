def calculate_emi(principal: float, annual_rate_percent: float, tenure_months: int) -> dict:
    """Calculate an indicative monthly EMI; this is not a loan approval or offer."""
    if principal <= 0 or annual_rate_percent < 0 or tenure_months <= 0:
        raise ValueError("Principal and tenure must be positive; rate cannot be negative.")
    monthly_rate = annual_rate_percent / 12 / 100
    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        emi = principal * monthly_rate * factor / (factor - 1)
    total = emi * tenure_months
    return {
        "principal": round(principal, 2),
        "annual_rate_percent": annual_rate_percent,
        "tenure_months": tenure_months,
        "monthly_emi": round(emi, 2),
        "total_payment": round(total, 2),
        "total_interest": round(total - principal, 2),
        "disclaimer": "Illustrative estimate only; not an approval, quote, or commitment to lend."
    }
