import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MODEL = "gpt-4.1"
EMBED_MODEL = "text-embedding-3-large"


# -------------------------------
# 1. IDEA EVALUATION
# -------------------------------
def evaluate_idea(idea):
    prompt = f"""
Evaluate this GenAI idea.

Return JSON format:
{{
"feasibility": "High/Medium/Low",
"usability": "High/Medium/Low",
"productivity": "High/Medium/Low",
"business_impact": "...",
"technical_complexity": "...",
"risks": "...",
"improvements": "...",
"merge_suggestion": "..."
}}

IDEA:
Title: {idea['Idea Title']}
Description: {idea['Description']}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


# -------------------------------
# 2. SCORING
# -------------------------------
def convert_score(value):
    mapping = {"High": 3, "Medium": 2, "Low": 1}
    for k in mapping:
        if k.lower() in value.lower():
            return mapping[k]
    return 0


# -------------------------------
# 3. EMBEDDINGS (for similarity)
# -------------------------------
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding


# -------------------------------
# 4. CLUSTER SIMILAR IDEAS
# -------------------------------
def find_similar_ideas(ideas, embeddings):
    similarity_matrix = cosine_similarity(embeddings)

    clusters = []

    for i in range(len(ideas)):
        for j in range(i + 1, len(ideas)):
            score = similarity_matrix[i][j]

            if score > 0.85:  # threshold
                clusters.append((ideas[i], ideas[j], round(score, 2)))

    return clusters


# -------------------------------
# MAIN PIPELINE
# -------------------------------
def run_agent(file_path):
    df = pd.read_excel(file_path)

    results = []
    embeddings = []
    idea_titles = []

    for _, row in df.iterrows():
        if pd.isna(row.get("Idea Title")):
            continue

        title = row["Idea Title"]
        desc = str(row.get("Description", ""))

        print(f"Evaluating: {title}")

        evaluation = evaluate_idea(row)

        # scoring
        feasibility_score = convert_score(evaluation)
        usability_score = convert_score(evaluation)
        productivity_score = convert_score(evaluation)

        total_score = feasibility_score + usability_score + productivity_score

        # embedding
        emb = get_embedding(title + " " + desc)

        embeddings.append(emb)
        idea_titles.append(title)

        results.append({
            "Idea Title": title,
            "Evaluation": evaluation,
            "Score": total_score
        })

    # similarity detection
    print("Finding similar ideas...")
    clusters = find_similar_ideas(idea_titles, embeddings)

    # save outputs
    pd.DataFrame(results).to_excel("evaluated_ideas.xlsx", index=False)

    pd.DataFrame(clusters, columns=["Idea 1", "Idea 2", "Similarity"]) \
        .to_excel("idea_clusters.xlsx", index=False)

    print("✅ Done!")
    print("📁 Files generated:")
    print("- evaluated_ideas.xlsx")
    print("- idea_clusters.xlsx")


if __name__ == "__main__":
    run_agent("Techathon_Ideas_Pfizer.xlsx")