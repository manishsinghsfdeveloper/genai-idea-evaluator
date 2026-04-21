import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load env
load_dotenv()
client = OpenAI()

MODEL = "gpt-4o-mini"

st.set_page_config(page_title="GenAI Idea Evaluator", layout="wide")

st.title("🚀 GenAI Idea Evaluation Agent")

# -------------------------------
# Input Mode Selection
# -------------------------------
mode = st.radio(
    "Choose Input Method:",
    ["Upload Excel", "Paste Idea"]
)

# -------------------------------
# Evaluation Function
# -------------------------------
def evaluate_idea(text):
    prompt = f"""
Evaluate this GenAI idea.

Return STRICT JSON:
{{
"feasibility": "High/Medium/Low",
"usability": "High/Medium/Low",
"productivity": "High/Medium/Low",
"business_impact": "...",
"risks": "...",
"improvements": "...",
"merge_suggestion": "..."
}}

IDEA:
{text}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


# -------------------------------
# Upload Excel
# -------------------------------
if mode == "Upload Excel":
    file = st.file_uploader("Upload Excel File", type=["xlsx"])

    if file:
        df = pd.read_excel(file)

        st.write("Preview:", df.head())

        if st.button("Evaluate Ideas"):
            results = []

            for _, row in df.iterrows():
                idea_text = " | ".join([str(v) for v in row.values])

                with st.spinner(f"Evaluating: {row.get('Idea Title', 'Idea')}"):
                    evaluation = evaluate_idea(idea_text)

                results.append({
                    "Idea": row.get("Idea Title", ""),
                    "Evaluation": evaluation
                })

            result_df = pd.DataFrame(results)

            st.success("✅ Evaluation Complete")
            st.dataframe(result_df)

            # Download
            st.download_button(
                "Download Results",
                result_df.to_csv(index=False),
                "evaluated_ideas.csv"
            )

# -------------------------------
# Paste Idea
# -------------------------------
else:
    idea_title = st.text_input("Idea Title")

    description = st.text_area("Description")
    problem = st.text_area("Business Problem")
    use_case = st.text_area("Use Case")
    impact = st.text_area("Expected Impact")
    users = st.text_area("Users")
    data = st.text_area("Data Required")
    kpi = st.text_area("KPIs")

    if st.button("Evaluate Idea"):
        idea_text = f"""
Title: {idea_title}
Description: {description}
Problem: {problem}
Use Case: {use_case}
Impact: {impact}
Users: {users}
Data: {data}
KPIs: {kpi}
"""

        with st.spinner("Evaluating..."):
            result = evaluate_idea(idea_text)

        st.success("✅ Done")
        st.json(result)