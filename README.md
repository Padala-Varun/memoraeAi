# 🧠 MemoraeAI

**AI that remembers what matters.**

MemoraeAI is a multi-agent memory system that gives AI assistants persistent, structured memory across conversations. It extracts, scores, deduplicates, and retrieves memories across four types — episodic, semantic, profile, and goals — using a three-database architecture.

Unlike typical chatbots that forget everything after a session, MemoraeAI builds a growing understanding of each user through automatic memory extraction, conflict resolution, and intelligent forgetting.

---

## ✨ Key Features

- **🔍 Automatic Memory Extraction** — Two-pass LLM pipeline detects facts, preferences, goals, and events from conversations with self-verification
- **⚖️ Importance Scoring** — LLM-based 1-10 scoring with explicit rubric ensures only meaningful information is stored
- **🔄 Deduplication** — Cosine similarity (Qdrant) and triple matching (Neo4j) prevent redundant memories
- **⚡ Conflict Resolution** — Contradicting facts are handled automatically: old facts marked as outdated, new facts stored as active
- **🧹 Smart Forgetting** — Decay-based re-ranking at retrieval time + background hard-delete for stale low-importance memories
- **📡 Parallel Retrieval** — Async retrieval from all three databases simultaneously for minimal latency
- **💬 Memory-Augmented Chat** — LLM responses are enriched with relevant memories, making conversations feel personal
- **🏗️ LangGraph Orchestration** — Two state graphs handle the memory extraction pipeline (async) and response generation (sync)

---

## 🏛️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Message                             │
└──────────┬──────────────────────────────────┬───────────────────┘
           │                                  │
           ▼                                  ▼
   ┌───────────────┐                 ┌─────────────────────┐
   │  Raw Storage   │                 │  Response Generation │
   │  (MongoDB)     │                 │  LangGraph (sync)    │
   └───────────────┘                 └──────────┬──────────┘
                                                │
                         ┌──────────────────────┼──────────────────┐
                         ▼                      ▼                  ▼
                  ┌─────────────┐      ┌──────────────┐   ┌──────────────┐
                  │   Qdrant     │      │    Neo4j      │   │   MongoDB    │
                  │  (Episodic)  │      │  (Semantic)   │   │ (Profile/    │
                  │              │      │              │   │  Goals)      │
                  └─────────────┘      └──────────────┘   └──────────────┘
                         │                      │                  │
                         └──────────┬───────────┘──────────────────┘
                                    ▼
                          ┌──────────────────┐
                          │  Context Builder  │
                          │  (token budget)   │
                          └────────┬─────────┘
                                   ▼
                          ┌──────────────────┐
                          │  Mistral LLM     │
                          │  (response)      │
                          └────────┬─────────┘
                                   ▼
                          ┌──────────────────┐         ┌──────────────────────┐
                          │  Response to     │────────▶│  Background Memory   │
                          │  User            │         │  Extraction (async)  │
                          └──────────────────┘         │  detect → score →    │
                                                       │  dedup → store       │
                                                       └──────────────────────┘
```

### Memory Types

| Type | Storage | Description |
|------|---------|-------------|
| **Episodic** | Qdrant (vectors) | Events, experiences, things that happened — "User went hiking last weekend" |
| **Semantic** | Neo4j (graph) | Structured facts as (subject, predicate, object) triples — "User works_at Google" |
| **Profile** | MongoDB (document) | Identity traits, preferences — name, communication style, interests |
| **Goals** | MongoDB (document) | Aspirations and objectives — "Learn Rust programming" |

### Memory Pipeline (LangGraph)

```
detect_memory ──▶ score_importance ──▶ store_memory ──▶ END
     │                   │                   │
     │ (2-pass LLM       │ (LLM 1-10        │ (route by type:
     │  extraction +     │  scoring with     │  Qdrant/Neo4j/
     │  self-verify)     │  rubric)          │  MongoDB + dedup
     │                   │                   │  + conflict check)
     ▼                   ▼                   ▼
  nothing found?      below threshold?    deduplicated?
     → END               → END              → update existing
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Backend** | Python 3.10+, FastAPI | REST API server |
| **Frontend** | React 19, Vite | Chat interface |
| **LLM** | Mistral AI (`mistral-small-2506`) | Reasoning, classification, memory extraction |
| **Embeddings** | Mistral AI (`mistral-embed`) | 1024-dim vector embeddings |
| **Vector DB** | Qdrant Cloud | Episodic memory (cosine similarity search) |
| **Graph DB** | Neo4j Aura | Semantic memory (knowledge graph, triples) |
| **Document DB** | MongoDB Atlas | Users, conversations, profiles, goals, audit log |
| **Orchestration** | LangChain + LangGraph | Pipeline state graphs |

---

## 📁 Project Structure

```
memoraeAi/
├── README.md
├── .gitignore
│
├── backend/
│   ├── .env                          # Environment variables (secrets)
│   ├── .env.example                  # Template for .env
│   ├── requirements.txt              # Python dependencies
│   ├── e2e_test.py                   # End-to-end test script
│   │
│   └── app/
│       ├── __init__.py
│       ├── main.py                   # FastAPI entry point + lifespan
│       ├── config.py                 # Pydantic settings from .env
│       │
│       ├── api/                      # API route handlers
│       │   ├── routes_chat.py        # /api/chat/send, /history, /sessions
│       │   ├── routes_user.py        # /api/user/login
│       │   └── routes_memory.py      # /api/memories/list, /forget
│       │
│       ├── db/                       # Database connectors
│       │   ├── mongodb.py            # Motor async client + collections
│       │   ├── qdrant_db.py          # Qdrant client + collection setup
│       │   └── neo4j_db.py           # Neo4j async driver + constraints
│       │
│       ├── schemas/                  # Pydantic data models
│       │   ├── memory.py             # ExtractedMemory, DetectorOutput, etc.
│       │   ├── user.py               # UserDocument
│       │   └── conversation.py       # ConversationMessage
│       │
│       ├── services/                 # Core business logic
│       │   ├── memory_detector.py    # Two-pass LLM memory extraction
│       │   ├── importance_scorer.py  # LLM-based importance scoring
│       │   ├── deduplication.py      # Qdrant + Neo4j dedup checks
│       │   ├── conflict_detection.py # Neo4j semantic fact upsert
│       │   ├── memory_store.py       # Routes memories to correct DB
│       │   ├── retriever.py          # Parallel async retrieval + decay
│       │   ├── context_builder.py    # Context assembly with token budget
│       │   ├── forgetting.py         # Hard forget + explicit user forget
│       │   ├── user_service.py       # User creation/lookup
│       │   └── conversation_service.py # Raw message storage
│       │
│       ├── graphs/                   # LangGraph state graphs
│       │   ├── memory_extraction.py  # detect → score → store (async)
│       │   └── response_generation.py # retrieve → context → LLM (sync)
│       │
│       └── scripts/                  # Standalone scripts
│           ├── hard_forget.py        # Background cleanup (cron job)
│           └── test_stage.py         # Pipeline test suite
│
└── frontend/
    ├── package.json
    ├── vite.config.js                # API proxy to backend
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx                   # Full chat UI with session management
        ├── App.css                   # Component styles
        └── index.css                 # Design system + theme
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **Node.js 18+** and npm
- **Mistral AI API key** — [Get one here](https://console.mistral.ai/)
- **MongoDB Atlas** cluster — [Free tier](https://www.mongodb.com/cloud/atlas)
- **Qdrant Cloud** cluster — [Free tier](https://cloud.qdrant.io/)
- **Neo4j Aura** instance — [Free tier](https://console.neo4j.io/)

### 1. Clone the Repository

```bash
git clone https://github.com/Padala-Varun/memoraeAi.git
cd memoraeAi
```

### 2. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
# Mistral AI
MISTRAL_API_KEY=your_mistral_api_key

# MongoDB Atlas
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/?appName=MemoraeAI
MONGODB_DATABASE=memorae_ai

# Neo4j Aura
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=your_username
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=your_database

# Qdrant Cloud
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key

# App
APP_ENV=development
LOG_LEVEL=INFO
CORS_ORIGINS=http://localhost:5173
```

### 4. Frontend Setup

```bash
cd ../frontend
npm install
```

### 5. Run the Application

Open **two terminals**:

**Terminal 1 — Backend:**
```bash
cd backend
.\venv\Scripts\activate          # Windows
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## 📡 API Reference

### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/user/login` | Create or find a user by username |

**Request:**
```json
{ "username": "varun" }
```

**Response:**
```json
{ "user_id": "uuid-here", "username": "varun" }
```

---

### Chat

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/chat/send` | Send a message and get AI response |
| `POST` | `/api/chat/history` | Get conversation history for a session |
| `POST` | `/api/chat/sessions` | List all chat sessions for a user |

**Send Message:**
```json
{
  "user_id": "uuid",
  "session_id": "optional-uuid",
  "message": "Hi! I love building AI systems."
}
```

**Response:**
```json
{
  "session_id": "uuid",
  "response": "That's exciting! What kind of AI systems...",
  "memories_extracted": true
}
```

---

### Memory Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/memories/list` | List all stored memories for a user |
| `POST` | `/api/memories/forget` | Explicitly forget memories matching a query |

**Forget Request:**
```json
{
  "user_id": "uuid",
  "search_text": "where I work"
}
```

**Response:**
```json
{
  "status": "completed",
  "deleted": { "episodic": 1, "semantic": 2, "goals": 0 },
  "total_deleted": 3,
  "message": "Removed 3 memory(ies) matching 'where I work'."
}
```

---

### Health Check

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Server health and database status |

---

## 🧠 How Memory Works

### 1. Extraction (Automatic, Background)

After every chat response, a background LangGraph pipeline runs:

1. **Pass 1 — Extraction**: LLM identifies candidate memories from the conversation using structured output
2. **Source Quote Validation**: Programmatic Python string check verifies `source_quote` exists in the actual conversation text
3. **Pass 2 — Verification**: LLM self-verifies each extraction (rejects hallucinations, outdated info)
4. **Importance Scoring**: Each memory is scored 1-10 using a calibrated rubric:
   - `9-10`: Life-critical (allergies, medical conditions)
   - `7-8`: Long-term identity (career, relationships)
   - `5-6`: Meaningful preferences (hobbies, interests)
   - `3-4`: Contextual facts (current projects)
   - `1-2`: Ephemeral (weather, mood)
5. **Storage**: Memories scoring ≥ 3 are routed to the appropriate database

### 2. Deduplication

- **Episodic**: Qdrant cosine similarity > 0.90 → update `last_accessed_at` instead of creating duplicate
- **Semantic**: Neo4j triple match (same subject + predicate) → boost confidence if same object, trigger conflict if different

### 3. Conflict Resolution

When a new fact contradicts an existing one (e.g., "works at Google" → "works at Microsoft"):

1. Existing fact is marked `status: "outdated"` with timestamp
2. New fact is created with `status: "active"`
3. Both actions are logged to the audit trail
4. Old fact is **never hard-deleted** immediately (kept for auditability)

### 4. Forgetting

**Soft Forgetting (at retrieval time):**
```
final_score = similarity × e^(-λ × days_since_access) × (importance / 10)
```
Memories with `final_score < threshold` are filtered out before reaching the LLM.

**Hard Forgetting (background job):**
```bash
python -m app.scripts.hard_forget          # Live deletion
python -m app.scripts.hard_forget --dry-run # Preview only
```
- Episodic: importance < 3 AND last accessed > 30 days → delete
- Semantic: status = outdated AND outdated > 60 days → delete

### 5. Context Assembly

Retrieved memories are assembled in priority order with token budget:

1. **User Profile** (highest priority — never truncated)
2. **Active Goals**
3. **Semantic Facts** (from Neo4j knowledge graph)
4. **Episodic Memories** (from Qdrant vector search)
5. **Recent Conversation** (lowest priority — truncated first)

---

## 🧪 Testing

### End-to-End Test

```bash
cd backend
python e2e_test.py
```

Tests the full flow: login → chat → memory extraction → conflict resolution → memory recall.

### Pipeline Test Suite

```bash
cd backend
python -m app.scripts.test_stage
```

Tests individual pipeline stages with scenarios:
1. **New fact** → should extract and store
2. **Duplicate fact** → should deduplicate
3. **Contradicting fact** → should resolve conflict
4. **Irrelevant small talk** → should not store anything

---

## ⚙️ Configuration

All settings are managed via environment variables (loaded by Pydantic Settings from `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `MISTRAL_API_KEY` | — | Mistral AI API key (required) |
| `REASONING_MODEL` | `mistral-small-2506` | Model for reasoning/classification |
| `EMBEDDING_MODEL` | `mistral-embed` | Model for embeddings |
| `EMBEDDING_DIMENSION` | `1024` | Vector dimension for Qdrant |
| `DEDUP_SIMILARITY_THRESHOLD` | `0.90` | Cosine similarity threshold for dedup |
| `IMPORTANCE_THRESHOLD` | `3` | Minimum importance score to store |
| `DECAY_LAMBDA` | `0.01` | Decay rate for forgetting filter |
| `FORGETTING_THRESHOLD` | `0.05` | Minimum final score to include in retrieval |
| `RETRIEVAL_TOP_K` | `5` | Number of episodic memories to retrieve |
| `CONTEXT_TOKEN_BUDGET` | `2000` | Max tokens for memory context |
| `HARD_FORGET_EPISODIC_DAYS` | `30` | Days before hard-deleting stale episodic memories |
| `HARD_FORGET_SEMANTIC_DAYS` | `60` | Days before hard-deleting outdated semantic facts |

---

## 📜 Audit Trail

Every memory operation is logged to the `memory_audit_log` collection in MongoDB:

```json
{
  "user_id": "uuid",
  "action": "conflict_outdated",
  "memory_type": "semantic_fact",
  "memory_id": "optional-id",
  "details": "Marked outdated: (user, works_at, google). Replaced by: (user, works_at, microsoft)",
  "timestamp": "2026-07-14T14:40:30Z"
}
```

Actions tracked: `dedup_update`, `dedup_skip`, `conflict_outdated`, `conflict_created`, `hard_forget_deleted`, `user_forget_request`.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with ❤️ by <a href="https://github.com/Padala-Varun">Varun Padala</a>
</p>
