"""Reranker model loader using sentence-transformers"""

from typing import Optional
import numpy as np


class RerankerModel:
    """Jina reranker model wrapper.
    
    Uses jina-reranker-v2-base-multilingual for document reranking.
    """
    
    MODEL_NAME = "jinaai/jina-reranker-v2-base-multilingual"
    REVISION = "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9"
    MAX_SEQ_LENGTH = 1024
    
    def __init__(self, device: Optional[str] = None):
        """Initialize the reranker model.
        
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
        
        from sentence_transformers import CrossEncoder
        
        self._model = CrossEncoder(
            self.MODEL_NAME,
            revision=self.REVISION,
            trust_remote_code=True,
            device=self._device,
        )
        self._loaded = True
    
    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """Rerank documents by relevance to query.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            top_k: Number of top results to return (None for all)
            
        Returns:
            List of dicts with 'index', 'score', and 'text' keys, sorted by score descending
        """
        self._load_model()
        
        # Create query-document pairs
        pairs = [(query, doc) for doc in documents]
        
        # Get scores
        scores = self._model.predict(pairs)
        
        # Create results
        results = [
            {"index": i, "score": float(scores[i]), "text": documents[i]}
            for i in range(len(documents))
        ]
        
        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        
        # Return top_k if specified
        if top_k is not None:
            results = results[:top_k]
        
        return results
    
    def score(self, query: str, document: str) -> float:
        """Score a single query-document pair.
        
        Args:
            query: The search query
            document: The document to score
            
        Returns:
            Relevance score
        """
        self._load_model()
        score = self._model.predict([(query, document)])[0]
        return float(score)
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
