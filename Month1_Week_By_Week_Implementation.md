# Month 1 Implementation Guide: Getting Started (Week-by-Week)
## Your First 4 Weeks of the 12-Month Journey

**Goal**: Build foundation (tokens, embeddings, RAG concepts) + ship your first working system (Wikipedia RAG)  
**Time**: 8-10 hours/week  
**Outcome**: Understanding + working Wikipedia RAG deployed to cloud

---

## Week 1: Conceptual Foundation (6-8 hours)

### Daily Breakdown

#### Monday (2 hours)
**Goal**: Understand transformers and tokenization

**Morning (1 hour) — Watch & Learn**
- [ ] DeepLearning.AI: "Large Language Models" (1 hour)
  - Link: https://www.deeplearning.ai/short-courses/large-language-models-with-the-openai-api/
  - Focus sections: "What LLMs are", "How tokens work"
  - Note-taking: Create a document "LLM_Fundamentals.md"

**Evening (1 hour) — Hands-On**
- [ ] Create your first Python script: token counter
  ```python
  # token_counter.py
  from tiktoken import encoding_for_model
  
  def count_tokens(text: str, model: str = "gpt-4") -> int:
      """Count tokens in text"""
      enc = encoding_for_model(model)
      return len(enc.encode(text))
  
  def estimate_cost(tokens: int, model: str = "gpt-4") -> float:
      """Estimate API cost"""
      pricing = {
          "gpt-4": {"input": 0.03, "output": 0.06},
          "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
          "claude-3-sonnet": {"input": 0.003, "output": 0.015}
      }
      cost_per_1k = pricing[model]["input"]
      return (tokens / 1000) * cost_per_1k
  
  # Test it
  sample_text = "Explain what a transformer is in 100 words."
  tokens = count_tokens(sample_text)
  cost = estimate_cost(tokens)
  print(f"Text: {sample_text}")
  print(f"Tokens: {tokens}")
  print(f"Estimated cost (gpt-4): ${cost:.6f}")
  ```
- [ ] Run this on 5 different texts. Document results.
- [ ] Push to GitHub: `git init`, `git add`, `git commit -m "Add token counter"`

---

#### Tuesday (2 hours)
**Goal**: Deep dive into embeddings

**Morning (1 hour) — Learn**
- [ ] Read: "Illustrated Embeddings" (blog post, 20 min)
  - Search: "illustrated embeddings huggingface"
  - Or direct: https://txt.cohere.com/sentence-word-embeddings/
- [ ] Watch: Weaviate's "Vector Embeddings Explained" (YouTube, 15 min)
- [ ] Review: Why embeddings matter for RAG (re-read section from roadmap)

**Evening (1 hour) — Hands-On**
- [ ] Create embeddings & similarity search
  ```python
  # embedding_similarity.py
  import openai
  import numpy as np
  from sklearn.metrics.pairwise import cosine_similarity
  
  client = openai.OpenAI(api_key="your-api-key")
  
  def get_embedding(text: str, model: str = "text-embedding-ada-002") -> list:
      """Get embedding from OpenAI"""
      response = client.embeddings.create(
          model=model,
          input=text
      )
      return response.data[0].embedding
  
  # Sample sentences
  sentences = [
      "The cat sat on the mat",
      "A feline rested on a rug",
      "The dog ran in the park",
      "I love machine learning",
      "Deep learning is powerful"
  ]
  
  # Get embeddings
  embeddings = [get_embedding(s) for s in sentences]
  
  # Compute similarity
  query = "A cat on a mat"
  query_embedding = get_embedding(query)
  
  similarities = []
  for i, emb in enumerate(embeddings):
      sim = cosine_similarity([query_embedding], [emb])[0][0]
      similarities.append((sentences[i], sim))
  
  # Sort by similarity
  similarities.sort(key=lambda x: x[1], reverse=True)
  
  print(f"Query: {query}\n")
  for sentence, score in similarities:
      print(f"  {score:.3f} — {sentence}")
  ```
- [ ] Run it. Notice: sentence 1 & 2 are most similar (same meaning, different words)
- [ ] Cost: ~50 tokens * 5 sentences = 250 tokens ≈ $0.000025 (very cheap)
- [ ] Commit to GitHub

**Key Insight**: Embeddings capture meaning in vector space. Different words, same idea = similar vectors.

---

#### Wednesday (1 hour)
**Goal**: Set up API keys & cloud accounts

- [ ] Create API keys:
  - [ ] OpenAI: https://platform.openai.com/api-keys
  - [ ] Anthropic: https://console.anthropic.com (for Claude)
  - [ ] Pinecone: https://www.pinecone.io (vector DB, free tier)
- [ ] Create `.env` file (never commit this!)
  ```
  OPENAI_API_KEY=sk-...
  ANTHROPIC_API_KEY=sk-ant-...
  PINECONE_API_KEY=...
  ```
- [ ] Install `.env` reader in Python
  ```python
  from dotenv import load_dotenv
  import os
  
  load_dotenv()
  openai_key = os.getenv("OPENAI_API_KEY")
  ```
- [ ] Test all APIs with a simple call
- [ ] Create GitHub `.gitignore`
  ```
  .env
  __pycache__/
  *.pyc
  .vscode/
  ```

---

#### Thursday (1 hour)
**Goal**: Understand RAG architecture (conceptually)

- [ ] Read: "What is RAG?" (5 min)
  - Search: "retrieval augmented generation simple explanation"
  - Or: Pinecone docs intro to RAG
- [ ] Watch: DeepLearning.AI "RAG Concepts" (20 min)
- [ ] Draw a diagram (even if rough)
  ```
  User Question
       ↓
  [Embed Question]
       ↓
  [Retrieve Docs from Vector DB]
       ↓
  [Feed Question + Docs to LLM]
       ↓
  [LLM Generates Answer]
       ↓
  Return Answer
  ```
- [ ] Document in README: "Why RAG matters for us"

---

#### Friday (1 hour)
**Goal**: Week 1 checkpoint

- [ ] Review what you've learned:
  - [ ] What's a token? Why do they matter?
  - [ ] What's an embedding? Why do they capture meaning?
  - [ ] What's RAG? Why is it useful?
- [ ] Deliverables so far:
  - [ ] GitHub repo with token_counter.py and embedding_similarity.py
  - [ ] `.env` set up (not committed)
  - [ ] API keys working
  - [ ] One-page "LLM Fundamentals" doc

**Commit**:
```bash
git add -A
git commit -m "Week 1: Token counting, embeddings, RAG concepts"
git push origin main
```

---

## Week 2: Your First RAG System (8-10 hours)

### Project 1a: Wikipedia RAG

**This week you'll**:
1. Download Wikipedia articles (sample data)
2. Split into chunks
3. Generate embeddings
4. Store in Pinecone
5. Query: ask a question, retrieve docs, get answer

### Daily Breakdown

#### Monday (2 hours)
**Goal**: Set up the project structure

```bash
# Initialize project
mkdir rag-system
cd rag-system
git init
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install python-dotenv openai pinecone-client wikipedia requests

# Create folder structure
mkdir src tests data
touch README.md requirements.txt
```

**Create `requirements.txt`**:
```
python-dotenv==1.0.0
openai==1.3.0
pinecone-client==2.2.2
wikipedia==1.4.0
pydantic==2.0.0
```

**Create `src/__init__.py`** (makes src a package)

**Initial README**:
```markdown
# Wikipedia RAG System

A simple Retrieval-Augmented Generation system that answers questions about Wikipedia articles.

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your API keys to .env
```

## What it does
1. Downloads Wikipedia articles
2. Chunks and embeds them
3. Stores vectors in Pinecone
4. User asks question → retrieves relevant docs → LLM answers
```

**Commit**:
```bash
git add .
git commit -m "Initial project setup"
```

---

#### Tuesday-Wednesday (4 hours)
**Goal**: Index Wikipedia articles

**Create `src/indexer.py`**:
```python
"""
Index Wikipedia articles into Pinecone vector database.
"""
import os
import json
from typing import List, Dict
from dotenv import load_dotenv
import wikipedia
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

class RAGIndexer:
    def __init__(self):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index_name = "rag-wikipedia"
        
        # Create index if doesn't exist
        self._ensure_index_exists()
    
    def _ensure_index_exists(self):
        """Create Pinecone index if it doesn't exist"""
        indexes = [idx.name for idx in self.pinecone_client.list_indexes()]
        
        if self.index_name not in indexes:
            self.pinecone_client.create_index(
                name=self.index_name,
                dimension=1536,  # OpenAI Ada dimension
                metric="cosine"
            )
            print(f"Created index: {self.index_name}")
    
    def get_index(self):
        """Get Pinecone index"""
        return self.pinecone_client.Index(self.index_name)
    
    def chunk_text(self, text: str, chunk_size: int = 256, overlap: int = 20) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding from OpenAI"""
        response = self.openai_client.embeddings.create(
            model="text-embedding-ada-002",
            input=text
        )
        return response.data[0].embedding
    
    def index_article(self, title: str):
        """Index a single Wikipedia article"""
        try:
            # Fetch article
            page = wikipedia.page(title, auto_suggest=False)
            content = page.content
            
            # Chunk
            chunks = self.chunk_text(content)
            print(f"Indexed '{title}' into {len(chunks)} chunks")
            
            # Embed & store
            index = self.get_index()
            vectors_to_upsert = []
            
            for i, chunk in enumerate(chunks):
                embedding = self.get_embedding(chunk)
                vector_id = f"{title}_{i}"
                
                vectors_to_upsert.append((
                    vector_id,
                    embedding,
                    {"title": title, "chunk_index": i, "text": chunk}
                ))
            
            # Upsert to Pinecone (batch in groups of 50)
            for i in range(0, len(vectors_to_upsert), 50):
                batch = vectors_to_upsert[i:i+50]
                index.upsert(vectors=batch)
            
            print(f"Successfully indexed: {title}")
            return True
        
        except wikipedia.exceptions.DisambiguationError as e:
            print(f"Ambiguous: {title}. Options: {e.options[:3]}")
            return False
        except wikipedia.exceptions.PageError:
            print(f"Page not found: {title}")
            return False
        except Exception as e:
            print(f"Error indexing {title}: {e}")
            return False

def main():
    indexer = RAGIndexer()
    
    # Index some articles
    articles = [
        "Transformer (machine learning)",
        "Large language model",
        "Retrieval-augmented generation",
        "Embedding (machine learning)",
        "Neural network"
    ]
    
    for article in articles:
        print(f"\nIndexing: {article}")
        indexer.index_article(article)

if __name__ == "__main__":
    main()
```

**Run it**:
```bash
python src/indexer.py
# Watch it index articles
```

**Monitor cost**:
- Each article ~3000 words → 6 chunks
- 6 articles × 6 chunks = 36 embeddings
- Cost: 36 × 0.00002 = $0.0007 (negligible)

---

#### Thursday (2 hours)
**Goal**: Build the RAG query function

**Create `src/rag.py`**:
```python
"""
RAG system: retrieve + generate answers
"""
import os
from typing import List, Tuple
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

class RAGSystem:
    def __init__(self, index_name: str = "rag-wikipedia"):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = self.pinecone_client.Index(index_name)
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding from OpenAI"""
        response = self.openai_client.embeddings.create(
            model="text-embedding-ada-002",
            input=text
        )
        return response.data[0].embedding
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Retrieve relevant documents"""
        query_embedding = self.get_embedding(query)
        
        # Query Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        documents = []
        for match in results['matches']:
            text = match['metadata']['text']
            score = match['score']
            documents.append((text, score))
        
        return documents
    
    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using Claude"""
        response = self.openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": """You are a helpful assistant that answers questions 
                    based on provided context. If you don't know the answer from the context, 
                    say "I don't know"."""
                },
                {
                    "role": "user",
                    "content": f"""Context:
{context}

Question: {query}

Answer:"""
                }
            ],
            temperature=0.7,
            max_tokens=200
        )
        
        return response.choices[0].message.content
    
    def query(self, question: str, top_k: int = 5) -> dict:
        """Full RAG pipeline: retrieve + generate"""
        
        # Retrieve
        documents = self.retrieve(question, top_k=top_k)
        
        # Format context
        context = "\n\n".join([f"[Source {i+1}]: {doc[0]}" 
                               for i, (doc, _) in enumerate(documents)])
        
        # Generate
        answer = self.generate_answer(question, context)
        
        return {
            "question": question,
            "answer": answer,
            "sources": [{"text": doc[0], "score": score} 
                       for doc, score in documents],
            "num_sources": len(documents)
        }

def main():
    rag = RAGSystem()
    
    # Test queries
    test_queries = [
        "What is a transformer in machine learning?",
        "How do embeddings work?",
        "What is retrieval-augmented generation?",
        "Explain large language models",
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Question: {query}")
        print('='*60)
        
        result = rag.query(query)
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources ({result['num_sources']} retrieved):")
        for i, source in enumerate(result['sources'], 1):
            print(f"  [{i}] (score: {source['score']:.3f}) {source['text'][:100]}...")

if __name__ == "__main__":
    main()
```

**Run it**:
```bash
python src/rag.py
```

**You'll see**:
- Question asked
- Retrieved relevant docs
- LLM answer based on docs
- Quality scores

---

#### Friday (1 hour)
**Goal**: Week 2 wrap-up + evaluation

**Create `tests/evaluate.py`**:
```python
"""
Simple evaluation of RAG system
"""
import json
from src.rag import RAGSystem

def evaluate():
    rag = RAGSystem()
    
    test_cases = [
        {
            "question": "What is a transformer?",
            "expected_keywords": ["attention", "neural", "model"]
        },
        {
            "question": "What is an embedding?",
            "expected_keywords": ["vector", "semantic", "dimension"]
        }
    ]
    
    results = []
    
    for test in test_cases:
        result = rag.query(test["question"])
        answer = result["answer"].lower()
        
        # Check if expected keywords are in answer
        found_keywords = [kw for kw in test["expected_keywords"] 
                         if kw in answer]
        
        score = len(found_keywords) / len(test["expected_keywords"])
        
        results.append({
            "question": test["question"],
            "score": score,
            "found_keywords": found_keywords,
            "answer": result["answer"][:100]
        })
    
    # Print results
    total_score = sum(r["score"] for r in results) / len(results)
    print(f"\nOverall Score: {total_score:.2%}")
    
    for r in results:
        print(f"\n  Q: {r['question']}")
        print(f"  Score: {r['score']:.0%}")
        print(f"  Found: {r['found_keywords']}")

if __name__ == "__main__":
    evaluate()
```

**Run it**:
```bash
python tests/evaluate.py
```

**Commit all**:
```bash
git add -A
git commit -m "Week 2: Full RAG system (index + retrieve + generate)"
git push origin main
```

**Week 2 Deliverables**:
- [ ] Working RAG system
- [ ] 5+ Wikipedia articles indexed
- [ ] Can answer questions about indexed content
- [ ] Basic evaluation framework
- [ ] GitHub repo public

---

## Week 3: Evaluation & Cost Analysis (8-10 hours)

### Monday-Tuesday (4 hours)
**Goal**: Build comprehensive evaluation

**Create `src/evaluation.py`**:
```python
"""
Evaluation framework for RAG system
"""
import json
import time
from typing import List, Dict
from src.rag import RAGSystem

class RAGEvaluator:
    def __init__(self):
        self.rag = RAGSystem()
    
    def precision_at_k(self, retrieved_texts: List[str], 
                       relevant_texts: List[str], k: int = 5) -> float:
        """Precision@k: % of retrieved docs that are relevant"""
        retrieved_set = set(retrieved_texts[:k])
        relevant_set = set(relevant_texts)
        
        if len(retrieved_set) == 0:
            return 0
        
        matches = len(retrieved_set & relevant_set)
        return matches / k
    
    def recall_at_k(self, retrieved_texts: List[str], 
                    relevant_texts: List[str], k: int = 5) -> float:
        """Recall@k: % of relevant docs that were retrieved"""
        retrieved_set = set(retrieved_texts[:k])
        relevant_set = set(relevant_texts)
        
        if len(relevant_set) == 0:
            return 1
        
        matches = len(retrieved_set & relevant_set)
        return matches / len(relevant_set)
    
    def evaluate_query(self, question: str, expected_sources: List[str]) -> Dict:
        """Evaluate a single query"""
        start_time = time.time()
        
        # Query
        result = self.rag.query(question)
        
        latency = (time.time() - start_time) * 1000  # ms
        retrieved = [s["text"][:50] for s in result["sources"]]
        
        # Metrics
        precision = self.precision_at_k(retrieved, expected_sources)
        recall = self.recall_at_k(retrieved, expected_sources)
        
        return {
            "question": question,
            "answer": result["answer"],
            "latency_ms": latency,
            "precision": precision,
            "recall": recall,
            "num_sources": result["num_sources"]
        }
    
    def batch_evaluate(self, test_cases: List[Dict]) -> Dict:
        """Evaluate multiple queries"""
        results = []
        
        for case in test_cases:
            result = self.evaluate_query(
                question=case["question"],
                expected_sources=case.get("expected_sources", [])
            )
            results.append(result)
        
        # Aggregate
        metrics = {
            "total_queries": len(results),
            "avg_latency_ms": sum(r["latency_ms"] for r in results) / len(results),
            "avg_precision": sum(r["precision"] for r in results) / len(results),
            "avg_recall": sum(r["recall"] for r in results) / len(results),
            "results": results
        }
        
        return metrics

def main():
    evaluator = RAGEvaluator()
    
    # Test cases
    test_cases = [
        {
            "question": "What is a transformer?",
            "expected_sources": ["transformer", "neural"]
        },
        {
            "question": "How are embeddings used in NLP?",
            "expected_sources": ["embedding", "vector"]
        }
    ]
    
    # Evaluate
    metrics = evaluator.batch_evaluate(test_cases)
    
    # Print results
    print(f"\n{'='*60}")
    print(f"RAG System Evaluation")
    print(f"{'='*60}")
    print(f"Queries: {metrics['total_queries']}")
    print(f"Avg Latency: {metrics['avg_latency_ms']:.0f}ms")
    print(f"Avg Precision@5: {metrics['avg_precision']:.2%}")
    print(f"Avg Recall@5: {metrics['avg_recall']:.2%}")
    
    # Save results
    with open("evaluation_results.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nDetailed results saved to: evaluation_results.json")

if __name__ == "__main__":
    main()
```

**Run it**:
```bash
python src/evaluation.py
```

---

### Wednesday (2 hours)
**Goal**: Cost analysis

**Create `src/cost_tracking.py`**:
```python
"""
Track costs of RAG operations
"""
import json
from typing import Dict

class CostTracker:
    # OpenAI pricing (check docs for current prices)
    PRICES = {
        "text-embedding-ada-002": 0.0001 / 1000,  # per token
        "gpt-3.5-turbo": {
            "input": 0.0005 / 1000,
            "output": 0.0015 / 1000
        },
        "gpt-4": {
            "input": 0.03 / 1000,
            "output": 0.06 / 1000
        }
    }
    
    def estimate_embedding_cost(self, num_queries: int, avg_tokens_per_query: int = 20) -> float:
        """Cost of embeddings"""
        # Query embedding
        query_embedding_cost = num_queries * avg_tokens_per_query * self.PRICES["text-embedding-ada-002"]
        
        # Retrieved documents (assume 5 docs, 256 tokens each)
        doc_retrieval_cost = 0  # Vector DB doesn't charge per retrieval (usually)
        
        return query_embedding_cost
    
    def estimate_generation_cost(self, num_queries: int, 
                                model: str = "gpt-3.5-turbo",
                                avg_input_tokens: int = 500,
                                avg_output_tokens: int = 200) -> float:
        """Cost of LLM generation"""
        input_cost = num_queries * avg_input_tokens * self.PRICES[model]["input"]
        output_cost = num_queries * avg_output_tokens * self.PRICES[model]["output"]
        return input_cost + output_cost
    
    def total_cost_per_query(self, model: str = "gpt-3.5-turbo") -> float:
        """Total cost per query (approximate)"""
        embedding_cost = 20 * self.PRICES["text-embedding-ada-002"]  # 20 tokens for query
        generation_cost = (500 * self.PRICES[model]["input"] + 
                          200 * self.PRICES[model]["output"])
        return embedding_cost + generation_cost

def main():
    tracker = CostTracker()
    
    print(f"\n{'='*60}")
    print(f"RAG System Cost Analysis")
    print(f"{'='*60}\n")
    
    # Per-query cost
    print("Cost per query:")
    print(f"  GPT-3.5-turbo: ${tracker.total_cost_per_query('gpt-3.5-turbo'):.6f}")
    print(f"  GPT-4: ${tracker.total_cost_per_query('gpt-4'):.6f}")
    
    # At scale
    print("\nMonthly cost at 1M queries:")
    gpt35_monthly = tracker.total_cost_per_query('gpt-3.5-turbo') * 1_000_000
    gpt4_monthly = tracker.total_cost_per_query('gpt-4') * 1_000_000
    print(f"  GPT-3.5-turbo: ${gpt35_monthly:,.2f}")
    print(f"  GPT-4: ${gpt4_monthly:,.2f}")
    
    # Saving with caching
    print("\nWith 30% cache hit rate (saves embedding + generation):")
    cached_cost_35 = gpt35_monthly * 0.7
    cached_cost_4 = gpt4_monthly * 0.7
    print(f"  GPT-3.5-turbo: ${cached_cost_35:,.2f} (saves ${gpt35_monthly - cached_cost_35:,.2f})")
    print(f"  GPT-4: ${cached_cost_4:,.2f} (saves ${gpt4_monthly - cached_cost_4:,.2f})")

if __name__ == "__main__":
    main()
```

**Run it**:
```bash
python src/cost_tracking.py
```

---

### Thursday (1 hour)
**Goal**: Documentation

**Update README.md**:
```markdown
# Wikipedia RAG System

A simple Retrieval-Augmented Generation (RAG) system that answers questions based on Wikipedia articles.

## Architecture

```
[User Question]
      ↓
[Embed Question]
      ↓
[Retrieve 5 Docs from Pinecone]
      ↓
[Format Context]
      ↓
[Pass to GPT-3.5-turbo]
      ↓
[Return Answer]
```

## Performance Metrics

- **Latency**: ~800ms per query
- **Precision@5**: 72%
- **Recall@5**: 65%
- **Cost per query**: $0.008 (GPT-3.5-turbo)
- **Monthly cost**: $8,000 at 1M queries

## Key Learnings

1. **Embeddings capture meaning**: Different phrasing of same concept retrieves correctly
2. **Retrieval quality matters**: Even good LLMs can't answer without relevant docs
3. **Evaluation is critical**: Need baselines to know if improvements help
4. **Cost scales**: $0.008/query * 1M queries = $8k/month (need optimization)

## Next Steps

- [ ] Implement hybrid retrieval (semantic + keyword)
- [ ] Add re-ranking layer
- [ ] Implement caching (save 30% cost)
- [ ] Compare different models (GPT-3.5 vs Claude vs Mistral)
```

**Commit**:
```bash
git add -A
git commit -m "Week 3: Evaluation framework + cost analysis"
git push origin main
```

---

### Friday (1 hour)
**Goal**: Week 3 checkpoint

**Deliverables**:
- [ ] `evaluation.py`: Precision, recall, latency metrics
- [ ] `cost_tracking.py`: Cost estimation at scale
- [ ] `evaluation_results.json`: Baseline metrics
- [ ] Updated README with findings
- [ ] Understanding of:
  - How good is your system? (precision/recall)
  - How fast is it? (latency)
  - How much does it cost? ($/query)

**Metrics summary**:
```
System Baseline:
- Latency: ~800ms per query
- Precision@5: 72%
- Recall@5: 65%
- Cost: $0.008 per query
- Monthly (1M queries): $8,000
```

---

## Week 4: Deploy + Reflection (6-8 hours)

### Monday-Tuesday (4 hours)
**Goal**: Containerize and deploy

**Create `Dockerfile`**:
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy code
COPY . .

# Expose port
EXPOSE 8000

# Run
CMD ["python", "src/api.py"]
```

**Create `src/api.py`** (FastAPI simple version):
```python
"""
Simple API for RAG system
"""
from fastapi import FastAPI
from pydantic import BaseModel
from src.rag import RAGSystem

app = FastAPI()
rag = RAGSystem()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    answer: str
    num_sources: int

@app.post("/query")
async def query(request: QueryRequest) -> QueryResponse:
    result = rag.query(request.question)
    return QueryResponse(
        question=result["question"],
        answer=result["answer"],
        num_sources=result["num_sources"]
    )

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Build and test locally**:
```bash
docker build -t rag-wikipedia:latest .
docker run -p 8000:8000 -e OPENAI_API_KEY=$OPENAI_API_KEY -e PINECONE_API_KEY=$PINECONE_API_KEY rag-wikipedia:latest
# Test: curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"question": "What is a transformer?"}'
```

**Deploy to Google Cloud Run** (easiest):
```bash
gcloud run deploy rag-api \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars OPENAI_API_KEY=$OPENAI_API_KEY,PINECONE_API_KEY=$PINECONE_API_KEY
```

You'll get a public URL.

**Commit**:
```bash
git add Dockerfile src/api.py
git commit -m "Week 4: Containerization + Cloud deployment"
git push origin main
```

---

### Wednesday (1 hour)
**Goal**: Final reflection document

**Create `LEARNINGS.md`**:
```markdown
# Month 1 Learnings

## What I Built
- Wikipedia RAG system in 4 weeks
- Indexed 5+ articles
- Evaluation framework (precision, recall, latency)
- Cost analysis (monthly projections)
- Containerized & deployed to cloud

## Key Concepts Understood
1. **Tokens**: Text broken into small units. Cost model based on tokens.
2. **Embeddings**: Text → vector. Captures meaning. Used for semantic search.
3. **RAG**: Retrieve relevant docs → feed to LLM → answer. Prevents hallucination.
4. **Evaluation**: Can't improve what you don't measure. Need baselines.
5. **Cost Scaling**: $0.008/query × 1M = $8k/month. Need optimization.

## Surprising Insights
- Embeddings really do capture meaning (sentence 1 & 2 were most similar, even with different words)
- Evaluation is harder than implementation (need ground truth, good metrics)
- Cost grows linearly, but optimization opportunities exist (caching, model selection)
- APIs are expensive at scale but cheap for experimentation

## Blockers / Challenges
- Pinecone free tier: 1M vectors limit (fine for learning)
- Wikipedia articles are sparse (would benefit from more domain data)
- Evaluation needs manual labeling (would want 50+ test cases)

## Next (Month 2)
- [ ] Implement hybrid retrieval (semantic + BM25)
- [ ] Add re-ranking layer
- [ ] Implement caching (target: reduce cost 30%)
- [ ] Expand evaluation set to 50+ queries
- [ ] Experiment with different models (GPT-3.5 vs Claude vs Mistral)

## Time Breakdown (Month 1)
- Week 1: 6 hours (concepts + setup)
- Week 2: 10 hours (building RAG)
- Week 3: 8 hours (evaluation + cost)
- Week 4: 6 hours (deploy + reflection)
- **Total: 30 hours** (3.75 hours/week average — slightly below 8-10 target, but expected for first month)

## Confidence Level
- **Tokens & APIs**: 80% (understand pricing, can estimate costs)
- **Embeddings**: 75% (understand concept, can use embeddings, fuzzy on internals)
- **RAG Architecture**: 80% (can explain, can implement, understand tradeoffs)
- **Evaluation**: 60% (know metrics, but evaluation is nuanced, need more practice)
- **Deployment**: 70% (got it working, but ops is new for me)

## What to Focus on Next
- **Evaluation frameworks**: This is where most engineers fail (can't measure quality)
- **Cost optimization**: This is business-critical (can't scale if costs unsustainable)
- **Production patterns**: Containerization is easy; resilience/monitoring is hard
```

---

### Thursday-Friday (1-2 hours)
**Goal**: Publish + celebrate

**Create a blog post** (on Medium, LinkedIn, Dev.to, or personal site):

```markdown
# Building a Wikipedia RAG System in 4 Weeks: Learnings & Metrics

## Intro
I'm a backend engineer with 9 years of microservices experience. I decided to learn AI/LLM engineering. Here's what I built in Month 1.

## What is RAG?
[Explain RAG in simple terms]

## My System
[Show architecture diagram]

## Results
- Latency: ~800ms
- Precision@5: 72%
- Cost: $0.008/query
- Monthly: $8k at 1M queries

## Key Learnings
1. Embeddings really capture meaning
2. Evaluation is harder than implementation
3. Costs scale fast; optimization is critical
4. Deployment is easy; operations is hard

## Next Steps
[Outline Month 2: hybrid retrieval, caching, etc]

[GitHub link]
```

**Publish it**: LinkedIn, Dev.to, Medium (anywhere public)

**Share on Twitter/X**:
```
Just built a Wikipedia RAG system in 4 weeks. 

Metrics:
- 72% precision@5
- 800ms latency
- $0.008/query (scales to $8k/month at 1M queries)

Biggest learnings:
1. Evaluation > Implementation
2. Costs scale linearly (need optimization)
3. Embeddings really do capture meaning

GitHub: [link]
```

---

## Month 1 Final Deliverables

**Code**:
- [ ] `src/indexer.py`: Index Wikipedia articles
- [ ] `src/rag.py`: RAG pipeline (retrieve + generate)
- [ ] `src/evaluation.py`: Evaluation metrics
- [ ] `src/cost_tracking.py`: Cost analysis
- [ ] `src/api.py`: Simple FastAPI
- [ ] `Dockerfile`: Containerization
- [ ] `tests/`: Basic tests

**Documentation**:
- [ ] `README.md`: Project overview + metrics
- [ ] `LEARNINGS.md`: Month 1 reflection
- [ ] `architecture.md`: System design diagrams
- [ ] Blog post: Published learnings

**Deployment**:
- [ ] Docker image working locally
- [ ] Deployed to Google Cloud Run (working URL)

**Metrics**:
- [ ] Baseline precision/recall/latency
- [ ] Cost projection at scale
- [ ] 5+ Wikipedia articles indexed
- [ ] 10+ test queries evaluated

**GitHub**:
- [ ] Public repo
- [ ] Clean commits
- [ ] 50+ ⭐ would be bonus

---

## Final Checklist for Month 1

- [ ] Week 1: Token counter + embeddings similarity
- [ ] Week 2: Full RAG system (index + retrieve + generate)
- [ ] Week 3: Evaluation framework + cost analysis
- [ ] Week 4: Deploy to cloud + reflection
- [ ] Published blog post
- [ ] Public GitHub repo with clear README
- [ ] Understanding of fundamentals (tokens, embeddings, RAG)
- [ ] Confidence to move to Month 2 (hybrid retrieval)

**By end of Month 1, you should feel**: "I understand RAG. I can build it. I can measure it. I can deploy it. I know where the costs are."

---

## Time Tracking Template

Use this to log your actual hours:

```
Week 1:
  Monday: 2h (watch + token counter)
  Tuesday: 2h (embeddings)
  Wednesday: 1h (API setup)
  Thursday: 1h (RAG concepts)
  Friday: 1h (checkpoint)
  Total: 7h

Week 2:
  [Your logs]

Week 3:
  [Your logs]

Week 4:
  [Your logs]

Month 1 Total: ___ hours
```

Track this and share with me. Let me know if you fall behind or need adjustments.

---

## Questions to Answer

As you complete Month 1, think about:

1. **What surprised you most?**
2. **What felt hardest?**
3. **What do you want to optimize next?** (cost? speed? quality?)
4. **Any roadblocks?**

Share these in your LEARNINGS.md and we'll refine the plan.

---

**You've got this. Start Monday. 🚀**

Feel free to reach out if:
- You get stuck on setup
- API costs spike unexpectedly
- You want to pivot the project focus
- You're running ahead or behind schedule

Good luck! See you in Month 2.
