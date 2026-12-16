import os
import time
import json
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, List
from google import genai
from google.genai import types
from google.genai.errors import ServerError

load_dotenv()

MODEL_ID = "gemini-3.5-flash-lite"


class TicketTriage(BaseModel):
    category: Literal[
        "Shipping & Delivery",
        "Product Reaction / Safety",
        "Damaged Packaging",
        "Billing & Refund",
        "Product Usage Inquiry",
        "Positive Praise",
    ] = Field(description="Primary issue category of the customer message.")
    sentiment: Literal["Positive", "Neutral", "Negative", "Critical"] = Field(
        description="Customer emotional tone and severity."
    )
    urgency_score: int = Field(
        ge=1, le=5, description="1 = low priority, 5 = immediate human escalation."
    )
    escalate_to_human: bool = Field(
        description="True if medical/skin irritation, damaged item, or billing dispute."
    )
    key_issue: str = Field(description="One-sentence summary of the customer's core point.")
    draft_reply: str = Field(
        description="Warm, concise, brand-safe customer support reply under 80 words."
    )


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in .env file.")
    return genai.Client(api_key=api_key)


def call_gemini_with_retry(client: genai.Client, contents: str, config: types.GenerateContentConfig, retries: int = 5):
    for attempt in range(1, retries + 1):
        try:
            return client.models.generate_content(
                model=MODEL_ID,
                contents=contents,
                config=config,
            )
        except ServerError as e:
            if attempt == retries:
                raise
            wait_time = attempt * 2
            print(f"  [503 busy, retrying in {wait_time}s... attempt {attempt}/{retries}]")
            time.sleep(wait_time)


def analyze_single_ticket(client: genai.Client, product: str, message: str) -> TicketTriage:
    prompt = f"""
    You are an AI Customer Experience Triage Specialist for a D2C skincare brand.
    Analyze the customer message below, classify it accurately, decide if urgent human escalation is needed,
    and draft a helpful, empathetic support response.

    Product: {product}
    Customer Message: "{message}"
    """

    response = call_gemini_with_retry(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TicketTriage,
            temperature=0.2,
        ),
    )
    return TicketTriage.model_validate_json(response.text)


def generate_executive_summary(client: genai.Client, triaged_records: List[dict]) -> str:
    prompt = f"""
    You are an AI Operations Analyst. Review these triaged D2C customer support records and write a concise
    executive summary in Markdown covering:
    1. Top Issue Breakdown (counts & patterns)
    2. High-Priority Escalations Requiring Immediate Action
    3. 2 Actionable Product/Ops Recommendations for the Team

    Records JSON:
    {json.dumps(triaged_records, indent=2)}
    """
    response = call_gemini_with_retry(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return response.text


def run_batch_pipeline(csv_path: str = "reviews.csv") -> dict:
    client = get_client()
    df = pd.read_csv(csv_path)
    results = []

    print(f"Processing {len(df)} customer tickets...\n")
    for _, row in df.iterrows():
        triage = analyze_single_ticket(client, row["product"], row["message"])
        record = {
            "ticket_id": row["ticket_id"],
            "customer_name": row["customer_name"],
            "product": row["product"],
            "channel": row["channel"],
            "original_message": row["message"],
            **triage.model_dump(),
        }
        results.append(record)
        print(
            f"[{record['ticket_id']}] {record['category']} | "
            f"Urgency: {record['urgency_score']}/5 | Escalate: {record['escalate_to_human']}"
        )

    summary_md = generate_executive_summary(client, results)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/triaged_tickets.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open("outputs/executive_summary.md", "w", encoding="utf-8") as f:
        f.write(summary_md)

    print("\nSaved outputs/triaged_tickets.json and outputs/executive_summary.md")
    return {"tickets": results, "executive_summary": summary_md}


if __name__ == "__main__":
    run_batch_pipeline()