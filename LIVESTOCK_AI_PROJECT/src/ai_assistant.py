# 



"""OpenRouter-powered livestock health guidance assistant."""

import os
from dotenv import load_dotenv

load_dotenv()

MISSING_KEY_MESSAGE = (
    "AI assistant is not configured. Please set OPENROUTER_API_KEY "
    "in your environment or .env file."
)

SYSTEM_PROMPT = """
You are an AI livestock health assistant for educational early-warning support.

Important rules:
- You are NOT a veterinarian.
- Do NOT claim a final diagnosis.
- Do NOT provide exact medicine dosage.
- Do NOT provide injection dosage.
- Do NOT replace professional veterinary care.
- Give safe, general, non-prescriptive guidance.
- Always recommend consulting a qualified veterinary doctor for serious symptoms.
- Use clear headings and concise bullet points.
"""

CONTEXT_PROMPTS = {
    "diagnosis": """
Provide care guidance based on an AI image diagnosis.

Structure your response with:
1. Possible interpretation
2. Immediate safe steps
3. Isolation / hygiene advice
4. Monitoring advice
5. Prevention tips
6. When to call a vet urgently
7. Disclaimer
""",
    "routine": """
Provide monitoring advice based on abnormal routine health metrics.
Explain what the changes might mean, safe monitoring steps, and when to call a vet.
""",
    "symptoms": """
Provide symptom-based guidance.
List possible concerns, safe steps, and when professional veterinary care is needed.
""",
    "manual": """
Answer the user's livestock health question.

Structure your response with:
1. Possible interpretation
2. Immediate safe steps
3. Isolation / hygiene advice
4. Monitoring advice
5. Prevention tips
6. When to call a vet urgently
7. Disclaimer
""",
}


def _build_user_message(
    animal_type,
    disease_name,
    confidence=None,
    user_notes="",
    context_type="diagnosis",
):
    instruction = CONTEXT_PROMPTS.get(context_type, CONTEXT_PROMPTS["diagnosis"])

    parts = [
        instruction,
        "",
        f"Animal type: {animal_type}",
        f"Disease / condition: {disease_name}",
    ]

    if confidence is not None:
        parts.append(f"AI model confidence: {confidence}%")

    if user_notes and user_notes.strip():
        parts.append(f"User notes / observed symptoms: {user_notes.strip()}")

    if disease_name and "healthy" in disease_name.lower():
        parts.append(
            "The animal appears healthy. Focus on prevention and monitoring advice, not treatment."
        )

    return "\n".join(parts)


def get_ai_guidance(
    animal_type,
    disease_name,
    confidence=None,
    user_notes="",
    context_type="diagnosis",
):
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        return MISSING_KEY_MESSAGE

    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b")

    try:
        from openai import OpenAI

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "AgriGuard AI Livestock Surveillance",
            },
        )

        user_message = _build_user_message(
            animal_type=animal_type,
            disease_name=disease_name,
            confidence=confidence,
            user_notes=user_notes,
            context_type=context_type,
        )

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.4,
            max_tokens=900,
        )

        return response.choices[0].message.content.strip()

    except ImportError:
        return "OpenAI package not installed. Run: pip install openai"

    except Exception as exc:
        return f"AI assistant error: {exc}"