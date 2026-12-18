# MediGPT Backend API

FastAPI + PostgreSQL + LangChain + Pinecone backend service for **MediGPT** — powering patient medical chat (SSE streaming, PDF/lab report Q&A, non-diagnostic image observations), patient clinical memory, Knowledge Base versioning & RAG retrieval, multilingual voice consultations (Whisper STT + neural TTS + local audio storage), and Admin AI cost/revenue telemetry (`ai_usage_logs`).

---

## Tech Stack

- **Framework:** FastAPI, Uvicorn (`app.main:app`)
- **Database:** PostgreSQL + SQLAlchemy AsyncIO + AsyncPG (`create_tables()` on startup)
- **Auth & Security:** PyJWT (`HS256`), Argon2 (`argon2-cffi`), role & permission RBAC (`patient` vs `admin`)
- **AI & Voice:** LangChain (`langchain-core`, `langchain-groq`, `langchain-openai`), `pypdf`, `edge-tts`
- **RAG:** Pinecone (`pinecone`), FastEmbed (`fastembed`), Hugging Face embedding model (`sentence-transformers/all-MiniLM-L6-v2`)
- **Testing & Linting:** `pytest`, `pytest-asyncio`, `aiosqlite`, `ruff`

---

## Repository Layout

```text
backend/
├── app/
│   ├── ai/                  # llm_factory, safety prompts, image_observer, report_analyzer, voice_assistant, usage_tracker
│   ├── models/              # User, PatientProfile, Conversation/Message, KB, VoiceSession/Turn, AiUsageLog
│   ├── rag/                 # embeddings, pinecone vector_store, chunking/indexing, retriever
│   ├── routes/              # auth, patient, chat, kb, voice, admin_ops
│   ├── schemas/             # Pydantic request/response DTOs
│   ├── storage/             # LocalAudioStorage for voice recordings & TTS replies
│   ├── config.py            # Pydantic BaseSettings reading from .env
│   ├── database.py          # Async engine, AsyncSessionLocal, create_tables(), check_db_health()
│   ├── security.py          # Password hashing & JWT creation/verification
│   ├── seed_admin.py        # CLI utility to create or update an admin account
│   └── main.py              # FastAPI app + CORS + /api/v1 router mounts
├── tests/                   # Pytest suites (test_app, test_chat, test_kb, test_patient, test_voice, test_admin_ops)
├── .env.example
├── Dockerfile
└── pyproject.toml
```

---

## API Modules (`/api/v1`)

- **Health:** `GET /api/v1/health` — checks API and PostgreSQL readiness
- **Auth (`/auth`):** `POST /register`, `POST /login`, `GET /me`, `PUT /admin/users/{user_id}/permissions`
- **Patient Profile & Memory (`/patient`):** `GET /profile`, `PUT /profile`, `PATCH /memory-preference`
- **Medical AI Chat (`/chat`):** conversations CRUD, SSE token streaming (`/stream`, `/stream-file`, `/stream-image`), `/messages/{message_id}/regenerate`
- **Knowledge Base & RAG (`/kb`):** admin RBAC (`kb:manage`) version management, document upload (`uploads/kb`), reindexing, version activation, similarity query preview
- **Multilingual Voice (`/voice`):** supported languages, session CRUD, `POST /sessions/{id}/turns` (Whisper STT + RAG/memory LLM reply + TTS synthesis + local audio storage under `uploads/voice`), audio playback endpoints
- **Admin Analytics (`/admin`):** admin RBAC (`ai_config:manage`) `GET /analytics/usage?days=30&plan_price_usd=19` reading `ai_usage_logs`

---

## Local Setup

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```

Update `.env` before running:
- `DATABASE_URL` — PostgreSQL async connection URI (e.g. `postgresql+asyncpg://<db_user>:<db_password>@localhost:5432/<db_name>`)
- `JWT_SECRET_KEY` — random 64+ character signing secret
- `CORS_ORIGINS` — JSON array including your frontend URL (e.g. `["http://localhost:3000"]`)
- `LLM_PROVIDER` (`groq` or `openai`), `LLM_MODEL`, and matching `GROQ_API_KEY` / `OPENAI_API_KEY`
- Optional RAG keys: `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `HF_EMBEDDING_MODEL`, `HUGGINGFACEHUB_API_TOKEN`
- Voice defaults: `WHISPER_MODEL`, `VOICE_LLM_MODEL`, `TTS_PROVIDER` (`edge`, `openai`, `groq`), `VOICE_UPLOAD_DIR`

### 3. Run the API Server
```powershell
uvicorn app.main:app --reload --port 8000
```

Startup automatically creates database tables via `create_tables()`. Interactive API docs are available at `http://localhost:8000/docs`.

### 4. Seed an Admin Account
```powershell
.\.venv\Scripts\python.exe -m app.seed_admin --email admin@medigpt.local --name "MediGPT Admin" --password "StrongAdminPassword123!"
```

By default this enables all admin permission keys (`users:read`, `users:manage`, `permissions:manage`, `kb:manage`, `ai_config:manage`). Pass `--permissions kb:manage ai_config:manage` to restrict permissions.

---

## Testing & Linting

All tests run against in-memory SQLite (`aiosqlite`) with FastAPI dependency overrides:

```powershell
.\.venv\Scripts\pytest.exe tests
.\.venv\Scripts\ruff.exe check app tests
```

---

## Docker

```powershell
docker build -t medigpt-backend .
docker run --env-file .env -p 8000:8000 medigpt-backend
```
