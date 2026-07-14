# MemoraeAI

Multi-Agent Memory System with Episodic, Semantic, Profile & Goals memory layers.

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, LangChain + LangGraph
- **Frontend:** React (Vite)
- **Vector DB:** Qdrant (episodic memory)
- **Graph DB:** Neo4j (semantic memory)
- **Document DB:** MongoDB (users, conversations, profile, goals)
- **LLM:** Mistral AI (mistral-small-2506 + mistral-embed)

## Setup

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
cp .env.example .env   # fill in credentials
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Architecture

```
User → Conversation → Raw Storage (MongoDB)
                    → Memory Detector (LLM classification)
                    → Dedup → Conflict Check → Importance Score
                    → Store (Qdrant / Neo4j / MongoDB)
                    
User Query → Retriever (parallel from all DBs)
           → Forgetting Filter → Context Builder → LLM Response
```
