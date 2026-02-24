"""Jina AI Local MCP Server

FastMCP server exposing local Jina AI models:
- embed: Text embeddings (jina-embeddings-v3)
- rerank: Document reranking (jina-reranker-v2)
- read_html: HTML to Markdown (ReaderLM-v2)
- segment: Semantic text segmentation
"""

import os
from typing import Optional

from fastmcp import FastMCP

from .models import EmbeddingModel, RerankerModel, ReaderModel, SemanticSegmenter

# Server configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "5678"))
DEVICE = os.getenv("DEVICE", None)  # Auto-detect if not set

# Create FastMCP app
app = FastMCP(
    name="Jina AI Local",
    instructions="本地部署的 Jina AI 模型服务: embeddings, reranker, reader, segmenter",
    version="0.1.0",
)

# Global model instances (lazy loaded)
_models: dict = {}


def get_embedding_model() -> EmbeddingModel:
    """Get or create the embedding model."""
    if "embedding" not in _models:
        _models["embedding"] = EmbeddingModel(device=DEVICE)
    return _models["embedding"]


def get_reranker_model() -> RerankerModel:
    """Get or create the reranker model."""
    if "reranker" not in _models:
        _models["reranker"] = RerankerModel(device=DEVICE)
    return _models["reranker"]


def get_reader_model() -> ReaderModel:
    """Get or create the reader model."""
    if "reader" not in _models:
        _models["reader"] = ReaderModel(device=DEVICE)
    return _models["reader"]


def get_segmenter() -> SemanticSegmenter:
    """Get or create the segmenter."""
    if "segmenter" not in _models:
        embedding_model = get_embedding_model()
        _models["segmenter"] = SemanticSegmenter(embedding_model)
    return _models["segmenter"]

def load_all_models():
    """Pre-load all models at startup."""
    import sys
    
    print("\n" + "=" * 50)
    print("Loading Jina AI models...")
    print("=" * 50)
    
    try:
        print("\n[1/4] Loading embeddings model (jina-embeddings-v3)...")
        model = get_embedding_model()
        model._load_model()
        print("      ✅ Embeddings model loaded")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        sys.exit(1)
    
    try:
        print("\n[2/4] Loading reranker model (jina-reranker-v2)...")
        model = get_reranker_model()
        model._load_model()
        print("      ✅ Reranker model loaded")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        sys.exit(1)

    try:
        print("\n[3/4] Loading reader model (ReaderLM-v2)...")
        model = get_reader_model()
        model._load_model()
        print("      ✅ Reader model loaded")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        sys.exit(1)

    try:
        print("\n[4/4] Segmenter ready (uses embeddings model)...")
        get_segmenter()
        print("      ✅ Segmenter ready")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("All models loaded successfully!")
    print("=" * 50 + "\n")

# ============================================================================
# MCP Tools
# ============================================================================


@app.tool()
async def embed(
    texts: list[str],
    task: str = "retrieval.query",
    truncate: bool = True,
) -> dict:
    """获取文本的嵌入向量。

    使用 jina-embeddings-v3 模型将文本转换为向量表示。

    Args:
        texts: 需要编码的文本列表
        task: 任务类型，影响使用的 LoRA 适配器
            - retrieval.query: 用于搜索查询
            - retrieval.passage: 用于索引文档
            - separation: 用于聚类
            - classification: 用于分类
            - text-matching: 用于语义相似度
        truncate: 是否自动截断超长文本

    Returns:
        包含嵌入向量和元数据的字典
    """
    try:
        model = get_embedding_model()

        if truncate:
            embeddings = model.truncate_and_encode(texts, task=task)
        else:
            embeddings = model.encode(texts, task=task)

        return {
            "success": True,
            "embeddings": embeddings.tolist(),
            "dimension": embeddings.shape[1] if len(embeddings) > 0 else 0,
            "count": len(embeddings),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.tool()
async def rerank(
    query: str,
    documents: list[str],
    top_k: Optional[int] = None,
) -> dict:
    """对文档进行重排序。

    使用 jina-reranker-v2 模型根据与查询的相关性对文档排序。

    Args:
        query: 搜索查询
        documents: 待排序的文档列表
        top_k: 返回前 k 个结果，None 表示返回全部

    Returns:
        包含排序结果的字典，每个结果包含 index, score, text
    """
    try:
        model = get_reranker_model()
        results = model.rerank(query, documents, top_k=top_k)

        return {
            "success": True,
            "results": results,
            "query": query,
            "total_documents": len(documents),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.tool()
async def read_html(
    html: str,
    max_new_tokens: int = 4096,
) -> dict:
    """将 HTML 转换为 Markdown。

    使用 ReaderLM-v2 模型将 HTML 内容转换为干净的 Markdown 格式。

    Args:
        html: HTML 内容
        max_new_tokens: 最大生成 token 数

    Returns:
        包含 Markdown 文本的字典
    """
    try:
        model = get_reader_model()
        markdown = model.html_to_markdown(html, max_new_tokens=max_new_tokens)

        return {
            "success": True,
            "markdown": markdown,
            "original_length": len(html),
            "result_length": len(markdown),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.tool()
async def segment(
    text: str,
    max_chunk_size: int = 512,
    similarity_threshold: float = 0.7,
) -> dict:
    """语义分割文本。

    基于句子间的语义相似度智能分割文本，保持语义连贯性。

    Args:
        text: 需要分割的文本
        max_chunk_size: 每个分块的最大 token 数（近似）
        similarity_threshold: 相似度阈值，低于此值时分割 (0-1)

    Returns:
        包含文本分块的字典
    """
    try:
        segmenter = get_segmenter()
        chunks = segmenter.segment(
            text,
            max_chunk_size=max_chunk_size,
            similarity_threshold=similarity_threshold,
        )

        return {
            "success": True,
            "chunks": chunks,
            "chunk_count": len(chunks),
            "original_length": len(text),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


# ============================================================================
# Server Entry Point
# ============================================================================

if __name__ == "__main__":
    load_all_models()
    app.run(
        transport="streamable-http",
        host=HOST,
        port=PORT,
        path="/jina-local-mcp",
    )
