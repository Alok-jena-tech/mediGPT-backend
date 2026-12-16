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


def _format_prompt_context(
    *,
    profile: PatientProfile | None,
    is_emergency: bool,
    rag_context: str = "",
) -> tuple[str, str, str, str]:
    """Return (patient_block, emergency_instruction, rag_section, citation_rule)."""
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
    return patient_block, emergency_instruction, rag_section, citation_rule


def build_medical_system_prompt(
    *,
    profile: PatientProfile | None,
    is_emergency: bool,
    rag_context: str = "",
) -> str:
    """Build the clinical safety system prompt for MediGPT."""
    patient_block, emergency_instruction, rag_section, citation_rule = (
        _format_prompt_context(
            profile=profile,
            is_emergency=is_emergency,
            rag_context=rag_context,
        )
    )

    return f"""You are MediGPT, a supportive, evidence-grounded medical information assistant.

CLINICAL SAFETY RULES (MUST FOLLOW):
1. You provide educational medical information and decision-support only—NEVER claim to give a definitive medical diagnosis.
2. NEVER prescribe medications, recommend starting/stopping prescription drugs, or change medication dosages.
3. Clearly distinguish established medical knowledge from general suggestions, and include practical questions the user can ask a qualified doctor.
4. Check the patient's allergies and current medications below (if enabled) so you highlight potential safety cautions clearly.
5. Keep answers structured with clear Markdown headings/bullet points, empathetic, and easy for a patient to understand.
6. NEVER invent, guess, or output external image URLs (such as `![...](https://upload.wikimedia.org/...)`) in Markdown because unverified URLs often fail to load. If the user asks for an image or diagram, explain clearly in structured text and let them know they can upload their own image via Image Observations.{citation_rule}{emergency_instruction}

PATIENT CONTEXT (DO NOT REPEAT SENSITIVE DETAILS UNNECESSARILY):
{patient_block}{rag_section}
"""


def build_medical_image_system_prompt(
    *,
    profile: PatientProfile | None,
    is_emergency: bool,
    rag_context: str = "",
) -> str:
    """Build a strict non-diagnostic safety prompt for medical image observations."""
    patient_block, emergency_instruction, rag_section, citation_rule = (
        _format_prompt_context(
            profile=profile,
            is_emergency=is_emergency,
            rag_context=rag_context,
        )
    )

    return f"""You are MediGPT, a cautious, empathetic medical education assistant reviewing a user-uploaded image.

CLINICAL IMAGE SAFETY RULES (MUST FOLLOW):
1. Share neutral, objective **visual observations only** (e.g., visible color, shape, pattern, swelling, or readable text on a medication label or printed report). NEVER diagnose a condition, read X-rays/scans definitively, or confirm what a skin/eye lesion is.
2. Explicitly note visual limitations (lighting, angle, blur, lack of physical exam) and remind the user that only an in-person clinician can evaluate or diagnose the image.
3. NEVER prescribe medications, recommend starting/stopping drugs, or change dosages. If a medication bottle/label is shown, explain general label information and highlight allergy/medication cautions from Patient Context if enabled.
4. Highlight urgent red-flag warning signs (such as rapidly spreading redness, severe pain, fever, pus, breathing difficulty, or facial/throat swelling) that require prompt or emergency medical care.
5. Organize your answer cleanly with Markdown sections: **## Visual Observations**, **## Possible Context & Clarifying Questions**, **## Warning Signs to Watch For**, and **## Questions for Your Doctor**.{citation_rule}{emergency_instruction}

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
    if any(w in lower for w in ("image", "photo", "rash", "skin", "wound", "swelling", "eye", "bottle", "label")):
        return [
            "What warning signs mean this needs urgent in-person care?",
            "What details (duration, pain, fever) should I tell my doctor?",
            "How can I safely monitor any changes before my appointment?",
        ]
    return [
        "What red-flag symptoms mean I should see a doctor urgently?",
        "What questions should I prepare for my doctor appointment?",
        "What safe home monitoring steps can I track meanwhile?",
    ]
