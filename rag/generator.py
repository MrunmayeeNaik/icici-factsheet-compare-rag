import os

from dotenv import load_dotenv

from groq import Groq

load_dotenv()

GEN_MODEL = "llama-3.1-8b-instant"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_comparison(chunk1, chunk2, user_query):
    """Build a prompt from two scheme chunks and ask Groq for a markdown comparison table.

    Args:
        chunk1: First month's chunk dict, with "month" and "content" keys.
        chunk2: Second month's chunk dict, with "month" and "content" keys.
        user_query: The user's scheme question that frames the comparison.

    Returns:
        The generated markdown string (comparison table plus key observations).
    """
    prompt = f"""System instruction: You are a mutual fund analyst assistant.
Given scheme data from two different months, output ONLY a markdown
comparison table with columns: Metric | {chunk1['month']} | {chunk2['month']} | Change
Rows should cover: NAV, AUM, 1M return, 3M return, 1Y return, expense ratio, exit load.
Use ▲ for increase, ▼ for decrease, — for no change.
After the table, write 2 bullet points of key observations.

{chunk1['month']} data:
{chunk1['content']}

{chunk2['month']} data:
{chunk2['content']}

User query: {user_query}"""

    response = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.2,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    sample_chunk1 = {
        "scheme_name": "Large Cap Fund",
        "content": "ICICI Prudential Large Cap Fund. NAV: 65.20. AUM: 45000 Cr. Expense Ratio: 1.05%. 1Y Return: 18.5%.",
        "month": "April 2026",
        "chunk_id": "april-2026-1",
    }

    sample_chunk2 = {
        "scheme_name": "Large Cap Fund",
        "content": "ICICI Prudential Large Cap Fund. NAV: 63.10. AUM: 43000 Cr. Expense Ratio: 1.05%. 1Y Return: 17.2%.",
        "month": "March 2026",
        "chunk_id": "march-2026-1",
    }

    result = generate_comparison(sample_chunk1, sample_chunk2, "Compare Large Cap Fund")

    print(result)
