# Jina AI Local MCP Server

本地部署的 Jina AI 模型 MCP 服务器。

## 功能

- **embed**: 文本嵌入向量生成 (jina-embeddings-v3)
- **rerank**: 文档重排序 (jina-reranker-v2)
- **read_html**: HTML 转 Markdown (ReaderLM-v2)
- **segment**: 语义分割

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python -m jina_local_mcp.server
```

## MCP 客户端连接

```python
from fastmcp import Client

async with Client("http://localhost:5678/jina-local-mcp") as client:
    result = await client.call_tool("embed", {"texts": ["Hello world"]})
```

## 模型

| 功能 | 模型 | 参数量 |
|------|------|--------|
| Embeddings | jina-embeddings-v3 | 570M |
| Reranker | jina-reranker-v2-base-multilingual | 278M |
| Reader | ReaderLM-v2 | 1.54B |

## 许可证

CC-BY-NC-4.0 (仅限非商业用途)
