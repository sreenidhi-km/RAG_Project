"""
Embeddings module for generating and managing vector embeddings.
"""

from typing import List
from langchain_community.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import config


class EmbeddingsManager:
    """Manage embeddings generation using various providers."""
    
    def __init__(self, use_openai: bool = True):
        """
        Initialize the embeddings manager.
        
        Args:
            use_openai: If True, use OpenAI embeddings; otherwise use HuggingFace
        """
        self.use_openai = use_openai
        self._embeddings = None
    
    @property
    def embeddings(self):
        """Get or create the embeddings model."""
        if self._embeddings is None:
            self._embeddings = self._create_embeddings()
        return self._embeddings
    
    def _create_embeddings(self):
        """Create the appropriate embeddings model."""
        if self.use_openai:
            if not config.OPENAI_API_KEY:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
            return OpenAIEmbeddings(
                openai_api_key=config.OPENAI_API_KEY,
                model=config.EMBEDDING_MODEL
            )
        else:
            # Use free HuggingFace embeddings
            return HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding
        """
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings
        """
        return self.embeddings.embed_documents(texts)


def get_embeddings(use_openai: bool = True):
    """
    Factory function to get embeddings model.
    
    Args:
        use_openai: If True, use OpenAI; otherwise use HuggingFace
        
    Returns:
        Embeddings model instance
    """
    manager = EmbeddingsManager(use_openai=use_openai)
    return manager.embeddings


if __name__ == "__main__":
    # Test embeddings (using HuggingFace to avoid API key requirement)
    print("Testing embeddings with HuggingFace...")
    embeddings = get_embeddings(use_openai=False)
    test_embedding = embeddings.embed_query("Hello, world!")
    print(f"Embedding dimension: {len(test_embedding)}")
