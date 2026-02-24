"""Reader model loader using transformers"""

from typing import Optional


class ReaderModel:
    """Jina ReaderLM model wrapper.
    
    Uses ReaderLM-v2 for HTML to Markdown conversion.
    Note: This is a seq2seq model, not an embedding model.
    """
    
    MODEL_NAME = "jinaai/ReaderLM-v2"
    REVISION = "1d07078459ee1e880a22d67387b5e683d50a6e4b"
    MAX_SEQ_LENGTH = 512000  # 512K context
    
    def __init__(self, device: Optional[str] = None):
        """Initialize the reader model.
        
        Args:
            device: Device to load model on ('cuda', 'cpu', or None for auto)
        """
        self._model = None
        self._tokenizer = None
        self._device = device
        self._loaded = False
    
    def _load_model(self):
        """Lazy load the model."""
        if self._loaded:
            return
        
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # Determine device
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load tokenizer and model
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_NAME,
            revision=self.REVISION,
            trust_remote_code=True,
        )
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_NAME,
            revision=self.REVISION,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if self._device == "cuda" else torch.float32,
        ).to(self._device)
        
        self._loaded = True
    
    def html_to_markdown(
        self,
        html: str,
        max_new_tokens: int = 4096,
    ) -> str:
        """Convert HTML to Markdown.
        
        Args:
            html: HTML content to convert
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Markdown formatted text
        """
        self._load_model()
        
        # Build prompt for the model
        prompt = f"Convert the following HTML to Markdown:\n\n{html}"
        
        # Tokenize
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.MAX_SEQ_LENGTH - max_new_tokens,
        ).to(self._device)
        
        # Generate
        import torch
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        
        # Decode
        result = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the markdown (remove the prompt)
        if "Convert the following HTML to Markdown:" in result:
            result = result.split("Convert the following HTML to Markdown:")[-1].strip()
            # Remove the original HTML from the output
            if html in result:
                result = result.replace(html, "").strip()
        
        return result
    
    def read_url(self, url: str) -> str:
        """Fetch and convert a URL to Markdown.
        
        Args:
            url: URL to fetch and convert
            
        Returns:
            Markdown formatted text
        """
        import requests
        
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        return self.html_to_markdown(response.text)
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
