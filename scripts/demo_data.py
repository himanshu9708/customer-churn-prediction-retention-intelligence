"""Generate small, fictional records for the isolated installation check."""
import csv
from pathlib import Path
from random import Random


def create_sample(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "customer_churn_dataset-training-master.csv"
    random = Random(42)
    with path.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "CustomerID", "Age", "Gender", "Tenure", "Usage Frequency", "Support Calls",
            "Payment Delay", "Subscription Type", "Contract Length", "Total Spend",
            "Last Interaction", "Churn",
        ])
        for number in range(1, 301):
            calls = random.randint(0, 10)
            churn = int(calls + random.randint(0, 8) > 9)
            writer.writerow([
                number, random.randint(18, 65), random.choice(["Female", "Male"]),
                random.randint(1, 60), random.randint(1, 30), calls, random.randint(0, 30),
                random.choice(["Basic", "Standard", "Premium"]),
                random.choice(["Annual", "Monthly", "Quarterly"]),
                random.randint(100, 1000), random.randint(1, 30), churn,
            ])


if __name__ == "__main__":
    create_sample(Path("data/raw"))
