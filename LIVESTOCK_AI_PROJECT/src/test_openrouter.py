from src.ai_assistant import get_ai_guidance

response = get_ai_guidance(
    animal_type="Cattle",
    disease_name="Foot and Mouth Disease",
    confidence=82,
    user_notes="Animal has mouth blisters, low appetite, and excessive salivation.",
    context_type="diagnosis",
)

print(response)