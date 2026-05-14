"""
Assignment 2: Pricing Agent with RAG — Chunking Strategies
Run: python assignment_2.py
"""

import os
import getpass
import shutil
import numpy as np
from collections import Counter


# ─────────────────────────────────────────────
# Shared state passed between tasks
# ─────────────────────────────────────────────
pricing_content = """
# DataFlow Platform - Pricing Guide

## DataFlow Analytics

### Starter Plan - $29/month
- Up to 5 users
- 10GB data storage
- Basic dashboards (up to 10)
- CSV and Excel data import
- Email support with 48-hour response time
- Data retention: 90 days
- API access: Not included
- Custom branding: Not included

### Pro Plan - $99/month
- Up to 25 users
- 100GB data storage
- Unlimited dashboards
- All data source integrations (50+ connectors)
- Priority email and chat support with 4-hour response time
- Data retention: 1 year
- API access: 10,000 calls/month
- Custom branding: Included
- Advanced analytics: Predictive modeling and anomaly detection
- Scheduled reports: Up to 50 per month

### Enterprise Plan - Custom Pricing (starting at $500/month)
- Unlimited users
- 10TB or more data storage
- Unlimited dashboards
- All integrations plus custom connectors
- 24/7 dedicated support with SLA guarantee
- Data retention: 7 years
- API access: Unlimited
- Custom branding: Full white-label
- SSO and SAML authentication
- On-premise deployment option
- Dedicated account manager

## DataFlow CRM

### Free Plan - $0/month
- Up to 2 users
- 1,000 contacts
- Basic pipeline management
- Email integration with Gmail and Outlook
- Community support only

### Growth Plan - $49/user/month
- Unlimited users
- 50,000 contacts
- Advanced pipeline management
- Email automation: Up to 5 sequences
- Standard reports
- 20+ app integrations including Slack and Zapier
- Chat and email support during business hours

### Scale Plan - $99/user/month
- Unlimited users and contacts
- Custom pipeline stages
- Full email and SMS integration
- Advanced automation builder
- AI-powered lead scoring
- Custom reports and dashboards
- 100+ app integrations
- Priority 24/7 support

### Enterprise Plan - $199/user/month
- Everything in Scale plan
- Dedicated customer success manager
- Custom AI models trained on your business data
- Advanced security including SOC2 and HIPAA compliance
- Custom SLA and dedicated infrastructure
- API access: Unlimited
- Revenue intelligence and forecasting

## DataFlow Storage

### Basic Plan - $9/month
- 500GB storage
- 1TB monthly transfer
- Basic CDN with 5 edge locations
- 99.9% uptime SLA
- Standard AES-256 encryption
- Web-based management console

### Standard Plan - $29/month
- 5TB storage
- 10TB monthly transfer
- Advanced CDN with 50+ edge locations
- 99.95% uptime SLA
- API access and SDK
- Version control with 30-day history
- Automated daily backups

### Premium Plan - $79/month
- 25TB storage
- Unlimited transfer
- Premium CDN with 150+ edge locations
- 99.99% uptime SLA
- Enterprise encryption with HSM support
- Version control with 1-year history
- Automated backups with cross-region replication
- Compliance reports for SOC2 and ISO 27001

## Bundles and Add-ons

### DataFlow Suite Bundle - $149/month
Combines Analytics Pro, CRM Growth, and Storage Standard into one package.
Save 35% compared to purchasing each product individually.
Best for growing teams that need complete data infrastructure.

### Security Add-on - $19/month
Advanced threat detection and SIEM integration.
Custom security policies and audit logging.
Available as an add-on for all DataFlow products.

### Training and Onboarding Package - $499 one-time fee
10 hours of guided onboarding sessions.
Custom workflow setup for your team.
Team training sessions included.
30 days of dedicated post-onboarding support.

## Billing and Policies

### Payment Options
Monthly and annual billing are both available.
Annual plans offer a 20% discount compared to monthly billing.
Accepted payment methods include major credit cards, PayPal, and wire transfers for Enterprise plans.

### Cancellation Policy
Monthly plans can be cancelled at any time and take effect immediately.
Annual plans require 30-day notice and are non-refundable after the 14-day grace period.
Upgrades take effect immediately with prorated credit for unused time.
Downgrades take effect at the end of the current billing cycle.

### Free Trials
All paid plans include a 14-day free trial with no credit card required.
Enterprise plans include a 30-day proof-of-concept period with dedicated support.
Trial accounts have full access to all features of the selected plan.

### Compliance and Security
All DataFlow products are SOC2 Type II certified.
HIPAA compliance is available on Enterprise plans only.
GDPR compliance tools are included in all plans at no extra cost.
All data is stored in ISO 27001 certified data centers.
"""


# ─────────────────────────────────────────────
# Setup functions
# ─────────────────────────────────────────────

def setup_api_key():
    """Prompt for Groq API key if not already set."""
    if "GROQ_API_KEY" not in os.environ:
        os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")
    print("API key configured.")


def setup_pricing_doc():
    """Write pricing_content to pricing_guide.md and return it."""
    with open("pricing_guide.md", "w") as f:
        f.write(pricing_content)
    print(f"Pricing guide saved: {len(pricing_content)} characters")
    return pricing_content


def setup_embeddings():
    """Initialize and return HuggingFace embeddings."""
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    test_vector = embeddings.embed_query("What is the price of the Pro plan?")
    print(f"Embeddings ready — dimension: {len(test_vector)}")
    return embeddings


# ─────────────────────────────────────────────
# Task 1: Fixed-Length Chunking (10 pts)
# ─────────────────────────────────────────────

def task1_fixed_length_chunking(pricing_content: str) -> list:
    """
    Split pricing_content into fixed-length chunks using CharacterTextSplitter.
    Returns the list of chunk strings.
    """
    from langchain_text_splitters import CharacterTextSplitter

    print("\n" + "=" * 60)
    print("TASK 1: Fixed-Length Chunking")
    print("=" * 60)

    splitter = CharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30,
        separator="\n"
    )
    chunks = splitter.split_text(pricing_content)

    print(f"Total chunks produced: {len(chunks)}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i + 1} (length: {len(chunk)}) ---")
        print(chunk)

    # Reflection: fixed-length splits at 300 chars regardless of plan boundaries,
    # so a plan like "Pro Plan" can be cut mid-feature-list if it exceeds 300 chars.
    return chunks


# ─────────────────────────────────────────────
# Task 2: Recursive Character Text Splitting (20 pts)
# ─────────────────────────────────────────────

def task2_recursive_splitting() -> dict:
    """
    Load pricing_guide.md and split with chunk sizes [100, 300, 600].
    Returns chunked_documents dict keyed by chunk size.
    """
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print("\n" + "=" * 60)
    print("TASK 2: Recursive Character Text Splitting")
    print("=" * 60)

    documents = TextLoader("pricing_guide.md").load()
    chunk_sizes = [100, 300, 600]
    chunked_documents = {}

    for size in chunk_sizes:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=int(size * 0.1)
        )
        chunks = splitter.split_documents(documents)
        chunked_documents[size] = chunks
        avg_len = sum(len(c.page_content) for c in chunks) / len(chunks)
        print(f"  chunk_size={size}: {len(chunks)} chunks, avg length={avg_len:.1f} chars")

    print("\n--- Chunks containing 'Pro Plan' at chunk_size=300 ---")
    for i, chunk in enumerate(chunked_documents[300]):
        if "Pro Plan" in chunk.page_content:
            print(f"\nChunk {i} (length: {len(chunk.page_content)}):\n{chunk.page_content}")

    # Reflection: size=600 keeps Pro Plan mostly intact; size=100 splits it into many pieces.
    # Larger chunks preserve context but may include unrelated content.
    return chunked_documents


# ─────────────────────────────────────────────
# Task 3: Markdown Header Chunking (20 pts)
# ─────────────────────────────────────────────

def task3_markdown_header_chunking(pricing_content: str) -> list:
    """
    Split pricing_content on markdown headers (#, ##, ###).
    Returns list of Document objects with metadata.
    """
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    print("\n" + "=" * 60)
    print("TASK 3: Markdown Header Chunking")
    print("=" * 60)

    headers_to_split_on = [
        ("#",   "Platform"),
        ("##",  "Product"),
        ("###", "Plan"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    md_chunks = splitter.split_text(pricing_content)

    print(f"Total markdown chunks: {len(md_chunks)}\n")
    for i, doc in enumerate(md_chunks):
        print(f"Chunk {i + 1} | Metadata: {doc.metadata}")
        print(doc.page_content[:150].strip())
        print()

    product_counts = Counter(
        doc.metadata.get("Product", "No Product") for doc in md_chunks
    )
    print("Chunks per Product:")
    for product, count in product_counts.items():
        print(f"  {product}: {count} chunks")

    # Reflection: metadata lets a pricing agent filter by product (e.g. only CRM plans).
    # Each ### section becomes one self-contained chunk — ideal for plan-level Q&A.
    return md_chunks


# ─────────────────────────────────────────────
# Task 4: Build Vector Stores & Compare Retrieval (20 pts)
# ─────────────────────────────────────────────

def task4_build_vector_stores(chunked_documents: dict, embeddings) -> dict:
    """
    Create a ChromaDB vector store for each chunk size.
    Run a test query and compare top-3 results across sizes.
    Returns vector_dbs dict keyed by chunk size.
    """
    from langchain_chroma import Chroma

    print("\n" + "=" * 60)
    print("TASK 4: Build Vector Stores & Compare Retrieval")
    print("=" * 60)

    vector_dbs = {}
    for size, chunks in chunked_documents.items():
        persist_dir = f"./pricing_chroma_{size}"
        if os.path.exists(persist_dir):
            shutil.rmtree(persist_dir)

        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir
        )
        vector_dbs[size] = db
        print(f"  chunk_size={size}: {db._collection.count()} documents indexed")

    query = "What features are included in the Analytics Pro plan?"
    print(f"\nQuery: {query}\n")
    for size, db in vector_dbs.items():
        print(f"--- Results for chunk_size={size} ---")
        results = db.similarity_search(query, k=3)
        for j, doc in enumerate(results):
            print(f"  Result {j + 1} (len={len(doc.page_content)}): {doc.page_content[:200].strip()}")
        print()

    # Reflection: chunk_size=300 typically returns the most complete Pro Plan description.
    # chunk_size=100 is too granular; chunk_size=600 may mix multiple plans together.
    return vector_dbs


# ─────────────────────────────────────────────
# Task 5: Build the Pricing Agent RAG Chain (20 pts)
# ─────────────────────────────────────────────

def task5_build_rag_chain(vector_dbs: dict, llm):
    """
    Build a RAG chain using the chunk_size=300 vector store and Groq LLaMA 3.1.
    Test it with sample pricing questions. Returns the rag_chain.
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    print("\n" + "=" * 60)
    print("TASK 5: Pricing Agent RAG Chain")
    print("=" * 60)

    retriever = vector_dbs[300].as_retriever(search_kwargs={"k": 4})

    pricing_prompt = ChatPromptTemplate.from_template(
        """You are a helpful pricing assistant for the DataFlow Platform.
Answer the user's question using ONLY the information provided in the context below.
Be precise with prices, plan names, and feature details.
If the context does not contain enough information, say "I don't have that information."

Context:
{context}

Question: {question}

Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | pricing_prompt
        | llm
        | StrOutputParser()
    )
    print("RAG chain built successfully!\n")

    questions = [
        "What is included in the Analytics Pro plan?",
        "Which plan should I choose for a team of 10 that needs CRM?",
        "What is the annual discount and how does it apply?",
        "Which plans include HIPAA compliance?",
    ]
    for question in questions:
        print(f"Q: {question}")
        answer = rag_chain.invoke(question)
        print(f"A: {answer}\n")

    return rag_chain


# ─────────────────────────────────────────────
# Bonus Part A: Semantic Chunking
# ─────────────────────────────────────────────

def bonus_semantic_chunking(pricing_content: str, embeddings) -> list:
    """
    Use SemanticChunker to split pricing_content at natural topic boundaries.
    Returns list of semantic chunk strings.
    """
    from langchain_experimental.text_splitter import SemanticChunker

    print("\n" + "=" * 60)
    print("BONUS Part A: Semantic Chunking")
    print("=" * 60)

    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70
    )
    chunks = splitter.split_text(pricing_content)

    print(f"Total semantic chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1} (length: {len(chunk)}):")
        print(chunk[:200].strip())

    # Reflection: semantic chunking groups related sentences (e.g. all billing policies
    # together) even if they span multiple markdown sections.
    return chunks


# ─────────────────────────────────────────────
# Bonus Part B: HyDE
# ─────────────────────────────────────────────

def bonus_hyde(llm):
    """
    Demonstrate HyDE (Hypothetical Document Embeddings) with BM25.
    Compares retrieval results with and without HyDE for a vague query.
    """
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from rank_bm25 import BM25Okapi

    print("\n" + "=" * 60)
    print("BONUS Part B: HyDE (Hypothetical Document Embeddings)")
    print("=" * 60)

    vague_query = "affordable option for a small startup with basic needs"

    # Build BM25 index
    documents = TextLoader("pricing_guide.md").load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=25)
    bm25_docs = splitter.split_documents(documents)
    bm25_texts = [doc.page_content for doc in bm25_docs]
    tokenized_corpus = [text.lower().split() for text in bm25_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    # Without HyDE
    print(f"Query: {vague_query}")
    print("\n--- Without HyDE ---")
    scores = bm25.get_scores(vague_query.lower().split())
    top3 = np.argsort(scores)[::-1][:3]
    for rank, idx in enumerate(top3):
        print(f"  Rank {rank + 1} (score={scores[idx]:.3f}): {bm25_texts[idx][:200].strip()}")

    # Generate hypothetical answer
    hyde_prompt = (
        f'Generate a realistic pricing plan description that answers: "{vague_query}". '
        "Write it as an actual pricing page entry with a plan name, price, and bullet features."
    )
    hypothetical_answer = llm.invoke(hyde_prompt).content
    print(f"\n--- Hypothetical Answer ---\n{hypothetical_answer[:400]}")

    # With HyDE
    print("\n--- With HyDE ---")
    combined = vague_query + " " + hypothetical_answer
    hyde_scores = bm25.get_scores(combined.lower().split())
    top3_hyde = np.argsort(hyde_scores)[::-1][:3]
    for rank, idx in enumerate(top3_hyde):
        print(f"  Rank {rank + 1} (score={hyde_scores[idx]:.3f}): {bm25_texts[idx][:200].strip()}")

    print("\n--- Comparison ---")
    print("Without HyDE: vague terms miss pricing vocabulary.")
    print("With HyDE   : hypothetical answer adds '$29', 'Starter', 'Basic' — better matches.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    # ── Setup ──────────────────────────────────
    setup_api_key()
    pricing_content_text = setup_pricing_doc()
    embeddings = setup_embeddings()

    # ── Task 1 ─────────────────────────────────
    task1_fixed_length_chunking(pricing_content_text)

    # ── Task 2 ─────────────────────────────────
    chunked_documents = task2_recursive_splitting()

    # ── Task 3 ─────────────────────────────────
    task3_markdown_header_chunking(pricing_content_text)

    # ── Task 4 ─────────────────────────────────
    vector_dbs = task4_build_vector_stores(chunked_documents, embeddings)

    # ── Task 5 ─────────────────────────────────
    from langchain_groq import ChatGroq
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, max_tokens=1024)
    task5_build_rag_chain(vector_dbs, llm)

    # ── Bonus ──────────────────────────────────
    bonus_semantic_chunking(pricing_content_text, embeddings)
    bonus_hyde(llm)

    print("\nAssignment 2 complete!")


if __name__ == "__main__":
    main()
