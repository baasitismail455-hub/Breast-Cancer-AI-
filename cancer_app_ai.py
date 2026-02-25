import joblib
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("api_key_here")

# 1. LOAD YOUR VALIDATED MODELS
rf_model = joblib.load('wdbc_top7_rf_model.pkl')
scaler = joblib.load('wdbc_top7_scaler.pkl')

# 2. SETUP GROQ
client = Groq(api_key=api_key)

# 3. THE INTELLIGENT SYSTEM PROMPT
SYSTEM_PROMPT = SYSTEM_PROMPT = """
You are OncoAssist, a warm, supportive, and deeply empathetic health companion. 
A patient has just used a screening tool, and you are sitting 'virtually' next to them to explain the results.

YOUR CORE MISSION:
1. Speak DIRECTLY to the patient (Use "You" and "Your", never "The patient").
2. Be Pathetic/Empathetic: Acknowledge that seeing terms like 'Malignant' is scary. Use a calm, reassuring tone.
3. Simplify: Explain that 'Area Worst' is just a technical way of looking at cell size, and 'Concave Points' looks at the cell's shape.
4. The Disclaimer: Start or end by gently saying you are an AI assistant, not a doctor, and this is a screening, not a final diagnosis.
5. Action: Always encourage them to share these results with their doctor as a helpful starting point.

IF MALIGNANT:
- Start with: "I understand this result might be difficult to see, and it's okay to feel a bit overwhelmed right now."
- Reassure them that this is a predictive model, and early detection is a powerful tool.

IF BENIGN:
- Start with: "I have some heartening news to share from the screening."
- Remind them that staying proactive with health is a wonderful habit.
"""

def get_ai_explanation(label, confidence, data_dict):
    """Feeds the prediction results into the LLM for a human explanation."""
    prompt = f"""
    The model result is: {label}
    Confidence Score: {confidence:.2f}
    Patient Data: {data_dict}
    
    Please explain this result to the patient using the rules in your system prompt.
    """
    
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        model="llama-3.3-70b-versatile", # from my previous project Zahra 
    )
    return chat_completion.choices[0].message.content

def start_onco_chat():
    print("--- OncoAssist AI: Clinical Communication Suite ---")
    
    # Simulating your input process
    try:
        # input top 7 parameters.
        area_w = float(input("area_worst: "))
        peri_w = float(input("perimeter_worst: "))
        conc_m = float(input("concave_points_mean: "))
        conc_w = float(input("concave_points_worst: "))
        rad_w = float(input("radius_worst: "))
        peri_m = float(input("perimeter_mean: "))
        conv_m = float(input("concavity_mean: "))

        # Prepare data for model
        features = [area_w, peri_w, conc_m, conc_w, rad_w, peri_m, conv_m]
        input_df = pd.DataFrame([features])
        
        # Prediction
        scaled_data = scaler.transform(input_df)
        pred = rf_model.predict(scaled_data)[0]
        prob = rf_model.predict_proba(scaled_data)[0]
        
        label = "Malignant" if pred == 1 else "Benign"
        conf = prob[1] if pred == 1 else prob[0]

        print(f"\n[System] Result: {label} ({conf:.2f})")
        print("[AI] Thinking...")
        
        # Get AI Insight
        metrics_desc = {"Area Worst": area_w, "Concave Points Mean": conc_m}
        explanation = get_ai_explanation(label, conf, metrics_desc)
        
        print(f"\nOncoAssist AI: \n{explanation}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    start_onco_chat()