import sqlite3
import os
from contextlib import closing
from pathlib import Path
from fastapi import FastAPI, HTTPException
from google import genai
from pydantic import BaseModel, Field

if __package__:
    from . import config
else:
    import config

# Load the Gemini API key from the environment 
GOOGLE_API_KEY = os.environ["GEMINI_API_KEY"] 
client = genai.Client(api_key=GOOGLE_API_KEY) 

# Initialize the FastAPI application 
app = FastAPI( title="Credit Risk Analysis API", 
              description="API that combines batch ML predictions with Gemini-generated risk explanations.", 
              version="1.0.0" )

# Define the response schema returned by the risk analysis endpoint
class RiskAnalysisResponse(BaseModel):
    client_id: int
    prediction: int
    risk_score: float = Field(ge=0, le=1, description="Uncalibrated model score. Higher values indicate higher predicted risk.")
    top_reasons: list[dict]
    counter_reason: dict
    ai_explanation: str


def get_client_data_from_db(client_id: int, db_name: str | Path = config.DATABASE_PATH):
    """Search for client's prediction and SHAP values from the database"""

    try:
        uri = Path(db_name).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM risk_predictions WHERE client_id = ?", (client_id,)
            ).fetchone()
        return dict(row) if row is not None else None
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="Prediction database unavailable. Verify that batch scoring has run and the database is accessible.",
        ) from exc

def generate_gemini_explanation(prediction: int, top_features: list, counter_reason: dict):
    """Generate a natural-language explanation using the Gemini API."""

    # Provide business definitions for all model features that may appear in the explanation 
    variable_dictionary = """
    Variable Dictionary:
    - LIMIT_BAL: Total amount of credit granted to the client, including individual and supplementary (family) credit.
    - SEX: Client's sex (1 = Male, 2 = Female).
    - EDUCATION: Client's education level (1 = Graduate school, 2 = University, 3 = High school, 4 = Others).
    - MARRIAGE: Client's marital status (1 = Married, 2 = Single, 3 = Others).
    - AGE: Client's age, in years.
    - PAY_1 to PAY_6: Monthly repayment status (PAY_1 = most recent month, PAY_6 = oldest month in the analyzed period). Scale: -2 = no consumption that month; -1 = bill paid on time; 0 = revolving credit used (minimum payment, no formal delay); 1 to 8 = number of months the payment was delayed.
    - BILL_AMT1 to BILL_AMT6: Bill statement amount for each of the last 6 months (BILL_AMT1 = most recent month). This is the amount that appeared on the bill, not necessarily what the client actually spent that month.
    - PAY_AMT1 to PAY_AMT6: Amount actually paid by the client in each of the last 6 months (PAY_AMT1 = most recent month).
    """

    # Select the appropriate language for risk-increasing and risk-reducing factors
    if prediction == 1:
        main_label = "most increased the risk"
        counter_label = "most contributed to reducing the risk"
    else:
        main_label = "most contributed to this client's low-risk assessment"
        counter_label = "pointed toward higher risk, despite the overall low-risk classification"
 
    ordinals = ["main", "second", "third"]

    # Convert the selected model factors into a concise prompt-ready format
    factors_text = ""
    for idx, f in enumerate(top_features):
        if f['feature'] is None:
            continue
        factors_text += f"- {ordinals[idx].capitalize()} factor that {main_label}: {f['feature']}\n"
 
    if not factors_text:
        factors_text = "- No relevant factor identified.\n"

    # Format the opposing factor separately from the main factors
    if counter_reason['feature'] is not None:
        counter_reason_text = f"- Factor that {counter_label}: {counter_reason['feature']}"
    else:
        counter_reason_text = "- No opposing factor was identified."

    # Convert the binary prediction into a human-readable classification
    classification_label = (
        "The model predicts default next month."
        if prediction == 1 else "The model predicts no default next month."
    )

    # Build the prompt with strict constraints to keep the explanation grounded
    prompt = f"""
    You are a senior credit risk analyst, translating technical model output for an account manager, with no statistical jargon.
 
    Important context about the data below:
    - The "factors" were identified using a technique called SHAP, which measures how much each variable contributed to THIS specific model decision.
    - This explains how the model reached this result, and is NOT a proven cause-and-effect relationship about the client's real-world behavior.
    - Write in associative terms (e.g., "the model identified X as the most relevant factor for this assessment"), never in causal terms (e.g., "the client is risky because X caused Y").
 
    Your only task is to write a professional, direct paragraph (maximum 4 lines) explaining to the account manager what most influenced this risk prediction.
 
    Strict rules:
    1. You are FORBIDDEN from inventing reasons, assuming behaviors, or adding any information not present in the data below.
    2. Base your answer ONLY on the listed factors and the Variable Dictionary below.
    3. Translate technical variable names (e.g., PAY_1) into plain business language, using the dictionary.
    4. Do not reference or explain any variable other than the ones listed in the Variable Dictionary.
    5. Do NOT mention technical terms like "SHAP", "weights", or impact "values" — describe relevance qualitatively (e.g., "the factor with the greatest influence was...").
    6. If a block of factors is empty (e.g., "No relevant factor identified"), state that clearly to the manager, without inventing a substitute.
 
    {variable_dictionary}
 
    CLIENT DATA:
    Model classification: {classification_label}
 
    Factors identified by the model for this classification:
    {factors_text}
    {counter_reason_text}
 
    Write the analysis:
    """
    
    try:
        # Use low temperature to reduce variation across requests.
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0.0
            )
        )
        return response.text.strip()
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        # Return an HTTP 502 error when the external AI service fails
        raise HTTPException(
            status_code=502,
            detail="Failed to generate the explanation via Gemini. Please try again later."
        )

# Expose the risk analysis endpoint for individual clients
@app.get("/api/clientes/{client_id}/analise-risco", response_model=RiskAnalysisResponse)
def analyze_client_risk(client_id: int):
    """ Retrieve the client's precomputed model results and generate an AI explanation. """ 

    # Retrieve the prediction and SHAP-derived factors generated by the batch processor
    client_data = get_client_data_from_db(client_id)
    
    if not client_data:
        raise HTTPException(status_code=404, detail="Client not found in the prediction database. "
                                            "Verify that batch processing has already processed this ID.")

    prediction = client_data['prediction']
    
    # Existing SQLite databases store the uncalibrated score under this column name.
    risk_score = client_data['risk_probability']
    
    # Structuring the main factors stored by the batch processor
    top_reasons = [
        {"feature": client_data['main_reason_1'], "shap_value": client_data['main_value_1']},
        {"feature": client_data['main_reason_2'], "shap_value": client_data['main_value_2']},
        {"feature": client_data['main_reason_3'], "shap_value": client_data['main_value_3']}
    ]

    # Structuring the strongest factor opposing the model's final classification
    counter_reason = {'feature': client_data['counter_reason_1'], "shap_value": client_data['counter_value_1']}
    
    # Translate the model output into a natural-language explanation
    ai_explanation = generate_gemini_explanation(prediction, top_reasons, counter_reason)
    
    # Return the structured prediction, explanatory factors, and generated analysis
    return {
        "client_id": client_id,
        "prediction": prediction,
        "risk_score": risk_score,
        "top_reasons": top_reasons,
        "counter_reason": counter_reason,
        "ai_explanation": ai_explanation
    }

if __name__ == "__main__":
    import uvicorn
    # Start the FastAPI 
    uvicorn.run(app, host="0.0.0.0", port=8000)
