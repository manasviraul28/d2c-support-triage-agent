# D2C Customer Review & Support Triage AI Agent

An automated LLM pipeline built with **Python, FastAPI, Pandas, Pydantic, and Google Gemini API** to triage high-volume D2C customer tickets across email, social DMs, and reviews.

## Features
- **Structured Classification:** Categorizes tickets (Shipping, Product Reaction/Safety, Damaged Packaging, Billing, Usage Inquiry, Praise) with strict Pydantic JSON validation.
- **Automated Escalation Routing:** Scores urgency (1–5) and flags skin irritation, damaged goods, or billing disputes for immediate human intervention.
- **Brand-Safe Response Drafting:** Generates concise, empathetic customer replies tailored to the product and channel.
- **Executive Operations Summary:** Compiles batch CSV data into an actionable Markdown insights report.
- **REST API:** Exposes `/triage` and `/batch-report` endpoints via FastAPI (`/docs`).

## Quickstart
1. Install dependencies: `python -m pip install google-genai pydantic pandas fastapi uvicorn python-dotenv`
2. Add your API key to `.env`: `GEMINI_API_KEY=your_key_here`
3. Run batch triage: `python triage_agent.py`
4. Launch API server: `python -m uvicorn app:app --reload`
