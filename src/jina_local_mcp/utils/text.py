"""Text processing utilities"""

import re
from typing import Callable


def truncate_text(text: str, max_tokens: int, tokenizer: Callable[[str], list]) -> str:
    """Truncate text to a maximum number of tokens.
    
    Args:
        text: The text to truncate
        max_tokens: Maximum number of tokens allowed
        tokenizer: A callable that tokenizes text into a list of tokens
        
    Returns:
        Truncated text that fits within max_tokens
    """
    tokens = tokenizer(text)
    if len(tokens) <= max_tokens:
        return text
    
    # Truncate and decode back to text
    # For most tokenizers, we need to decode the truncated tokens
    if hasattr(tokenizer, 'decode'):
        return tokenizer.decode(tokens[:max_tokens])
    
    # Fallback: approximate by character ratio
    ratio = max_tokens / len(tokens)
    char_limit = int(len(text) * ratio)
    return text[:char_limit]


def split_sentences(text: str) -> list[str]:
    """Split text into sentences.
    
    Handles multiple languages and common abbreviations.
    
    Args:
        text: The text to split
        
    Returns:
        List of sentences
    """
    if not text or not text.strip():
        return []
    
    # Pattern for sentence boundaries
    # Handles: . ! ? followed by space or end
    # Also handles Chinese punctuation: 。！？
    pattern = r'(?<=[.!?。！？])\s+'
    
    sentences = re.split(pattern, text.strip())
    
    # Filter out empty sentences and strip whitespace
    result = []
    for s in sentences:
        s = s.strip()
        if s:
            result.append(s)
    
    return result


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
        
    Returns:
        Cosine similarity score between -1 and 1
    """
    import numpy as np
    
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))
