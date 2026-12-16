from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from triage_agent import get_client, analyze_single_ticket, run_batch_pipeline, TicketTriage

app = FastAPI(
    title="D2C Customer Review & Support Triage AI Agent",
    description="Automated LLM triage, escalation routing, response drafting, and insights API.",
    version="1.0.0",
)


class TicketRequest(BaseModel):
    product: str
    message: str


@app.get("/")
def health_check():
    return {"status": "running", "service": "D2C Support Triage AI Agent"}


@app.post("/triage", response_model=TicketTriage)
def triage_ticket(payload: TicketRequest):
    try:
        client = get_client()
        return analyze_single_ticket(client, payload.product, payload.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-report")
def generate_batch_report():
    try:
        return run_batch_pipeline("reviews.csv")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))