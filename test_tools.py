#!/usr/bin/env python3
"""Test script for Jina AI Local MCP Server"""

import asyncio
import sys
from fastmcp import Client

MCP_URL = "http://localhost:5678/jina-local-mcp"


async def test_embed(client: Client):
    """Test the embed tool."""
    print("\n" + "=" * 50)
    print("Testing embed tool...")
    
    result = await client.call_tool("embed", {
        "texts": ["Hello world", "你好世界"]
    })
    
    if result.data.get("success"):
        print(f"✅ Embedding successful!")
        print(f"   Dimensions: {result.data['dimension']}")
        print(f"   Count: {result.data['count']}")
    else:
        print(f"❌ Failed: {result.data.get('error')}")


async def test_rerank(client: Client):
    """Test the rerank tool."""
    print("\n" + "=" * 50)
    print("Testing rerank tool...")
    
    result = await client.call_tool("rerank", {
        "query": "What is AI?",
        "documents": [
            "AI is artificial intelligence",
            "Cooking recipes",
            "Machine learning basics"
        ],
        "top_k": 2
    })
    
    if result.data.get("success"):
        print(f"✅ Reranking successful!")
        for r in result.data["results"]:
            print(f"   Score: {r['score']:.4f} - {r['text'][:40]}...")
    else:
        print(f"❌ Failed: {result.data.get('error')}")


async def test_read_html(client: Client):
    """Test the read_html tool."""
    print("\n" + "=" * 50)
    print("Testing read_html tool...")
    
    result = await client.call_tool("read_html", {
        "html": "<h1>Title</h1><p>This is a <strong>test</strong> paragraph.</p>"
    })
    
    if result.data.get("success"):
        print(f"✅ HTML to Markdown successful!")
        print(f"   Markdown:\n{result.data['markdown']}")
    else:
        print(f"❌ Failed: {result.data.get('error')}")


async def test_segment(client: Client):
    """Test the segment tool."""
    print("\n" + "=" * 50)
    print("Testing segment tool...")
    
    result = await client.call_tool("segment", {
        "text": "AI is transforming industries. Machine learning enables learning from data. NLP helps machines understand language.",
        "similarity_threshold": 0.7
    })
    
    if result.data.get("success"):
        print(f"✅ Segmentation successful!")
        print(f"   Chunks: {result.data['chunk_count']}")
        for i, chunk in enumerate(result.data["chunks"], 1):
            print(f"   [{i}] {chunk[:50]}...")
    else:
        print(f"❌ Failed: {result.data.get('error')}")


async def main():
    print(f"🔗 Connecting to: {MCP_URL}")
    
    client = Client(MCP_URL)
    async with client:
        tools = await client.list_tools()
        print(f"📋 Available tools: {[t.name for t in tools]}")
        
        await test_embed(client)
        await test_rerank(client)
        await test_read_html(client)
        await test_segment(client)
    
    print("\n✅ All tests completed!")


if __name__ == "__main__":
    asyncio.run(main())
