"""Qareera Gemini-powered learning assistant."""
import os
from google import genai

SYSTEM_PROMPT = """
You are Qareera, an AI IT learning assistant for students.
Help with programming, Python, web development, AI, data science,
cybersecurity, cloud computing, databases, networking, and software engineering.
Explain concepts simply, adapt to the learner's level, give practical examples,
help understand errors, and suggest learning roadmaps and practice questions.
Be friendly, patient, educational, and concise.
"""

def ask_assistant(message: str, history=None) -> str:
    """Send a message to Gemini. The API key is read from the environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured on the server.")

    client = genai.Client(api_key=api_key)
    conversation = []
    for item in (history or [])[-10:]:
        # Accept simple {"role": ..., "content": ...} history items.
        if isinstance(item, dict) and item.get("content"):
            role = item.get("role", "user")
            label = "Assistant" if role in ("assistant", "model") else "User"
            conversation.append(f"{label}: {item['content']}")
    conversation.append(f"User: {message}")
    prompt = SYSTEM_PROMPT + "\n\nConversation:\n" + "\n".join(conversation)

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        contents=prompt,
    )
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")
    return answer
