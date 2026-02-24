"""Embeddings model loader using sentence-transformers"""

from typing import Optional
import numpy as np


class EmbeddingModel:
    """Jina embeddings model wrapper.
    
    Uses jina-embeddings-v3 for text embeddings.
    """
    
    MODEL_NAME = "jinaai/jina-embeddings-v3"
    REVISION = "f1944de"
    EMBEDDING_DIM = 1024
    MAX_SEQ_LENGTH = 8192
    
    # Available task types for jina-embeddings-v3
    TASK_TYPES = [
        "retrieval.query",
        "retrieval.passage",
        "separation",
        "classification",
        "text-matching",
    ]
    
    def __init__(self, device: Optional[str] = None):
        """Initialize the embedding model.
        
        Args:
            device: Device to load model on ('cuda', 'cpu', or None for auto)
        """
        self._model = None
        self._device = device
        self._loaded = False
    
    def _load_model(self):
        """Lazy load the model."""
        if self._loaded:
            return
        
        from sentence_transformers import SentenceTransformer
        
        self._model = SentenceTransformer(
            self.MODEL_NAME,
            revision=self.REVISION,
            trust_remote_code=True,
            device=self._device,
        )
        self._loaded = True
    
    def encode(
        self,
        texts: list[str],
        task: str = "retrieval.query",
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode texts to embeddings.
        
        Args:
            texts: List of texts to encode
            task: Task type for the embedding (affects the LoRA adapter used)
            normalize: Whether to normalize embeddings to unit length
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        self._load_model()
        
        if task not in self.TASK_TYPES:
            raise ValueError(f"Invalid task type: {task}. Must be one of {self.TASK_TYPES}")
        
        embeddings = self._model.encode(
            texts,
            task=task,
            normalize_embeddings=normalize,
        )
        
        return np.array(embeddings)
    
    def truncate_and_encode(
        self,
        texts: list[str],
        task: str = "retrieval.query",
        max_tokens: int = 8192,
    ) -> np.ndarray:
        """Truncate texts and encode to embeddings.
        
        Args:
            texts: List of texts to encode
            task: Task type for the embedding
            max_tokens: Maximum tokens per text
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        from ..utils.text import truncate_text
        
        self._load_model()
        tokenizer = self._model.tokenizer
        
        truncated_texts = [
            truncate_text(text, max_tokens, tokenizer.encode)
            for text in texts
        ]
        
        return self.encode(truncated_texts, task=task)
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
