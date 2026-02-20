# backend/monitoring.py

def compare_scans(previous, current):

    if previous is None:
        return "No previous scan available for comparison."

    change = ((current["lesion_score"] - previous.lesion_score) / previous.lesion_score) * 100

    if change > 15:
        return f"Lesion activation increased by {change:.2f}% compared to previous scan. Disease progression detected."
    elif change < -15:
        return f"Lesion activation decreased by {abs(change):.2f}%. Improvement observed, possible treatment response."
    else:
        return "No significant progression detected compared to previous scan."