"""Input validation shared by the Gradio UI and the HTTP API."""
import re
import uuid

# Input limits. The question goes into several LLM prompts and search queries,
# so very long input only costs tokens and rate limit without helping retrieval.
MAX_QUERY_CHARS = 500
DECAY_OPTIONS = ("linear", "log", "none")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def validate_inputs(query, session_id, decay_config):
    """Normalise user input. Returns (query, session_id, decay_config, error_message).

    The query is stripped of control characters and surrounding whitespace.
    A session id that is not a UUID (for example one edited in the browser)
    is replaced with a fresh one, so it can never address another session's
    rows by guesswork. Unknown decay values fall back to "linear".
    """
    text = "".join(" " if ch.isspace() and ch not in "\n\t" else ch for ch in str(query or ""))
    query = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t").strip()
    if not (isinstance(session_id, str) and _UUID_RE.match(session_id)):
        session_id = str(uuid.uuid4())
    if decay_config not in DECAY_OPTIONS:
        decay_config = "linear"
    error = None
    if len(query) > MAX_QUERY_CHARS:
        error = (f"Your question is {len(query)} characters long. Please keep it under "
                 f"{MAX_QUERY_CHARS} characters; a short, specific question retrieves better papers.")
    return query, session_id, decay_config, error
