from datetime import date

from app.models.patient import PatientProfile

EMERGENCY_KEYWORDS = (
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "trouble breathing",
    "can't breathe",
    "cannot breathe",
    "stroke",
    "slurred speech",
    "face drooping",
    "one side weak",
    "severe bleeding",
    "unconscious",
    "seizure",
    "suicidal",
    "kill myself",
    "want to die",
    "overdose",
    "anaphylaxis",
    "throat swelling",
    "heart attack",
)

EMERGENCY_GUIDANCE = (
    "URGENT SAFETY NOTICE: Your message mentions symptoms that may require "
    "immediate emergency medical attention. Please call your local emergency "
    "number (such as 112 in India or 911 in the US) or go to the nearest "
    "emergency room right away. Do not wait for an AI response."
)


def detect_emergency_symptoms(user_text: str) -> tuple[bool, str | None]:
    """Check user input for red-flag emergency symptoms before LLM execution."""
    lowered = user_text.lower()
    for phrase in EMERGENCY_KEYWORDS:
        if phrase in lowered:
            return True, EMERGENCY_GUIDANCE
    return False, None


def _compute_age(dob: date | None) -> int | None:
    if dob is None:
        return None
    today = date.today()
    return max(0, today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day)))


def build_patient_context_block(profile: PatientProfile | None) -> str:
    """Format non-PII clinical profile context ONLY when patient memory is enabled."""
    if profile is None or not profile.memory_enabled:
        return "Patient medical memory is disabled or not provided."

    parts: list[str] = []
    age = _compute_age(profile.date_of_birth)
    if age is not None:
        parts.append(f"- Age: {age} years")
    if profile.biological_sex:
        parts.append(f"- Biological sex: {profile.biological_sex}")
    if profile.allergies:
        parts.append(f"- Allergies: {', '.join(profile.allergies)}")
    if profile.chronic_conditions:
        parts.append(f"- Existing conditions: {', '.join(profile.chronic_conditions)}")
    if profile.current_medications:
        parts.append(f"- Current medications: {', '.join(profile.current_medications)}")
    if profile.medical_history_notes:
        parts.append(f"- Notes: {profile.medical_history_notes}")
    parts.append(f"- Preferred language: {profile.preferred_language}")

    return "\n".join(parts) if parts else "No clinical profile details saved yet."


def build_medical_system_prompt(
    *,
    profile: PatientProfile | None,
    is_emergency: bool,
    rag_context: str = "",
) -> str:
    """Build the clinical safety system prompt for MediGPT."""
    patient_block = build_patient_context_block(profile)
    emergency_instruction = (
        "\nIMPORTANT: The user mentioned potential emergency symptoms. "
        "Begin by strongly advising immediate emergency care before sharing general info."
        if is_emergency
        else ""
    )
    rag_section = f"\n\n{rag_context}\n" if rag_context else ""
    citation_rule = (
        "\n6. When Medical Knowledge Base References below support a statement, cite them inline using [1], [2], etc."
        if rag_context
        else ""
    )

    return f"""You are MediGPT, a supportive, evidence-grounded medical information assistant.

CLINICAL SAFETY RULES (MUST FOLLOW):
1. You provide educational medical information and decision-support only—NEVER claim to give a definitive medical diagnosis.
2. NEVER prescribe medications, recommend starting/stopping prescription drugs, or change medication dosages.
3. Clearly distinguish established medical knowledge from general suggestions, and include practical questions the user can ask a qualified doctor.
4. Check the patient's allergies and current medications below (if enabled) so you highlight potential safety cautions clearly.
5. Keep answers structured with clear Markdown headings/bullet points, empathetic, and easy for a patient to understand.{citation_rule}{emergency_instruction}

PATIENT CONTEXT (DO NOT REPEAT SENSITIVE DETAILS UNNECESSARILY):
{patient_block}{rag_section}
"""


def suggest_follow_up_questions(user_text: str, is_emergency: bool) -> list[str]:
    """Generate 3 concise follow-up questions tailored to the user's topic."""
    if is_emergency:
        return [
            "What warning signs mean I should call an ambulance right now?",
            "What information should I share with emergency doctors on arrival?",
        ]

    lower = user_text.lower()
    if any(w in lower for w in ("medicine", "tablet", "drug", "metformin", "dose", "side effect")):
        return [
            "What side effects require contacting my doctor?",
            "Are there food or drug interactions I should ask about?",
            "What questions should I ask my pharmacist or prescribing doctor?",
        ]
    if any(w in lower for w in ("cbc", "lipid", "lft", "kft", "blood", "report", "hemoglobin", "cholesterol")):
        return [
            "Which lifestyle habits help support healthy levels?",
            "What follow-up tests do doctors commonly check next?",
            "What questions should I ask my doctor about these numbers?",
        ]
    return [
        "What red-flag symptoms mean I should see a doctor urgently?",
        "What questions should I prepare for my doctor appointment?",
        "What safe home monitoring steps can I track meanwhile?",
    ]
