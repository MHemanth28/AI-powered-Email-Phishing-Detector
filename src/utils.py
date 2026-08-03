import re
import logging
from typing import List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def extract_urls(text: str) -> List[str]:
    """Extract HTTP/HTTPS URLs from arbitrary text."""
    pattern = re.compile(
        r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+(?::\d+)?(?:/[^\s<>"{}|\\^`\[\]]*)?',
        re.IGNORECASE
    )
    return pattern.findall(text)

def sanitize_text(text: str) -> str:
    """Normalize whitespace for ML input."""
    if not isinstance(text, str):
        return ""
    return re.sub(r'\s+', ' ', text).strip()

def split_raw_email(raw_text: str) -> Tuple[str, str]:
    """Split raw RFC 5322 email into headers and body."""
    if not raw_text:
        return "", ""
    for delimiter in ["\n\n", "\r\n\r\n"]:
        parts = raw_text.split(delimiter, 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    return "", raw_text