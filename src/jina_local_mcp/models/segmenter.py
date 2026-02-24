"""Semantic segmenter using embeddings"""

from typing import Optional
from .embeddings import EmbeddingModel
from ..utils.text import split_sentences, cosine_similarity


class SemanticSegmenter:
    """Semantic text segmenter.
    
    Splits text into chunks based on semantic similarity between sentences.
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        default_threshold: float = 0.7,
        default_max_chunk_size: int = 512,
    ):
        """Initialize the segmenter.
        
        Args:
            embedding_model: The embedding model to use for similarity calculation
            default_threshold: Default similarity threshold for splitting
            default_max_chunk_size: Default maximum chunk size in tokens
        """
        self.embedder = embedding_model
        self.default_threshold = default_threshold
        self.default_max_chunk_size = default_max_chunk_size
    
    def segment(
        self,
        text: str,
        max_chunk_size: int = 512,
        similarity_threshold: float = 0.7,
    ) -> list[str]:
        """Segment text into semantic chunks.
        
        Algorithm:
        1. Split text into sentences
        2. Compute embeddings for each sentence
        3. Calculate cosine similarity between adjacent sentences
        4. Split where similarity drops below threshold
        5. Merge small chunks up to max_chunk_size
        
        Args:
            text: Text to segment
            max_chunk_size: Maximum chunk size in approximate tokens
            similarity_threshold: Threshold for splitting (0-1)
            
        Returns:
            List of text chunks
        """
        # Split into sentences
        sentences = split_sentences(text)
        
        if len(sentences) <= 1:
            return sentences if sentences else []
        
        # Get embeddings for all sentences
        embeddings = self.embedder.encode(sentences, task="separation")
        
        # Calculate similarities between adjacent sentences
        similarities = []
        for i in range(len(sentences) - 1):
            sim = cosine_similarity(embeddings[i].tolist(), embeddings[i + 1].tolist())
            similarities.append(sim)
        
        # Find split points (where similarity drops below threshold)
        split_points = [0]  # Start of text
        for i, sim in enumerate(similarities):
            if sim < similarity_threshold:
                split_points.append(i + 1)
        split_points.append(len(sentences))  # End of text
        
        # Create chunks from split points
        chunks = []
        for i in range(len(split_points) - 1):
            start = split_points[i]
            end = split_points[i + 1]
            chunk = " ".join(sentences[start:end])
            chunks.append(chunk)
        
        # Merge small chunks
        merged_chunks = self._merge_small_chunks(chunks, max_chunk_size)
        
        return merged_chunks
    
    def _merge_small_chunks(
        self,
        chunks: list[str],
        max_chunk_size: int,
    ) -> list[str]:
        """Merge chunks that are too small.
        
        Args:
            chunks: List of chunks to potentially merge
            max_chunk_size: Maximum chunk size in approximate tokens
            
        Returns:
            List of merged chunks
        """
        if not chunks:
            return []
        
        # Rough estimate: 1 token ≈ 4 characters
        char_limit = max_chunk_size * 4
        
        merged = []
        current_chunk = chunks[0]
        
        for chunk in chunks[1:]:
            # If current chunk is small enough, merge with next
            if len(current_chunk) < char_limit // 2:
                current_chunk = current_chunk + " " + chunk
            else:
                merged.append(current_chunk)
                current_chunk = chunk
        
        # Don't forget the last chunk
        if current_chunk:
            merged.append(current_chunk)
        
        return merged
    
    def segment_by_tokens(
        self,
        text: str,
        max_tokens: int = 512,
        overlap: int = 50,
    ) -> list[str]:
        """Segment text by token count with overlap.
        
        This is a simpler alternative to semantic segmentation.
        
        Args:
            text: Text to segment
            max_tokens: Maximum tokens per chunk
            overlap: Number of overlapping tokens between chunks
            
        Returns:
            List of text chunks
        """
        # Ensure model is loaded to get tokenizer
        self.embedder._load_model()
        tokenizer = self.embedder._model.tokenizer
        
        # Tokenize
        tokens = tokenizer.encode(text, add_special_tokens=False)
        
        if len(tokens) <= max_tokens:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
            
            # Move start with overlap
            start = end - overlap if end < len(tokens) else end
        
        return chunks
