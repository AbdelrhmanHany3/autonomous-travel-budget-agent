# Autonomous Travel & Budget Planning Agent (AIM414)

A simple, readable **LangChain** autonomous agent that plans realistic trips, checks travel rules from a local **RAG** knowledge base (ChromaDB), calls custom Python tools through a **FastMCP** server over `stdio`, validates exact budgets with a 10% safety buffer, and asks for user confirmation before saving itineraries.

Includes both a clean **CLI (`main.py`)** and an interactive **Streamlit Web UI (`app.py`)** for live demos.

## Team Members & Roles

- **عبدالرحمن هاني صبحي عبدالفتاح (23014956)** - Agent & Orchestration (LangChain loop, lifecycle logging, `max_iterations=8`, short-term memory, prompts, Pydantic schemas)
- **محمد طارق علي عويس (23012778)** - Tools & MCP Server (custom tools, input/output validation, save confirmation check, FastMCP `stdio` server and client setup)
- **محمد محمود محمد أبوعوف (23013068)** - RAG & Evaluation (12 travel documents, cleaning/chunking/embedding script, ChromaDB store, cited retrieval tool, test cases)

## Project Structure

```text
travel_planner_agent/
├── agent/
│   └── travel_agent.py        # LangChain ReAct agent, MCP client, memory, lifecycle logs
├── data/
│   ├── flights_and_hotels.json
│   ├── budget_guidelines.json
│   └── exchange_rates.json
├── mcp_server/
│   └── server.py              # FastMCP server (stdio) with 3 tools + 1 resource
├── prompts/
│   ├── system_prompt.txt      # Externalized instructions
│   ├── replan_prompt.txt
│   └── citation_rules.txt
├── rag/
│   ├── documents/             # 12 curated travel policy Markdown files
│   ├── build_rag.py           # Loading, cleaning, chunking, embedding, ChromaDB
│   └── retriever.py           # search_travel_knowledge_base tool (top k=4)
├── tests/
│   └── run_tests.py           # 6 core test cases from the proposal
├── outputs/                   # Saved itinerary JSON files (generated after confirmation)
├── schemas.py                 # Pydantic v2 schemas
├── main.py                    # Interactive CLI runner
├── app.py                     # Interactive Streamlit Web UI for live demos
├── .env.example               # API key template (never commit real .env)
└── requirements.txt
```

## Setup Instructions

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install dependencies (including Streamlit for the web UI):
   ```bash
   pip install -r requirements.txt
   pip install streamlit
   ```
3. Copy `.env.example` to `.env` and add your API key (e.g. `GOOGLE_API_KEY` with `GEMINI_MODEL=gemini-3.5-flash-lite`, `OPENAI_API_KEY`, or `LLM_PROVIDER=ollama` for local Ollama):
   ```bash
   cp .env.example .env
   ```
4. Build the local RAG ChromaDB vector store (uses `all-MiniLM-L6-v2` locally, no paid key needed):
   ```bash
   python -m rag.build_rag
   ```
5. Run the unit test suite (checks tools, validation, safety gate, and 12 RAG documents):
   ```bash
   python tests/run_tests.py
   ```
6. Run the autonomous agent:
   - **Web UI (Recommended for live demo):**
     ```bash
     streamlit run app.py
     ```
   - **CLI (Terminal):**
     ```bash
     python main.py
     ```

> Tip: After the first run downloads `all-MiniLM-L6-v2`, you can set `HF_HUB_OFFLINE=1` in `.env` to load the embedding model offline with no Hugging Face Hub warning.

## MCP Server Details

- **Server name**: `travel-mcp-server`
- **Transport**: `stdio`
- **Manual startup**: `python -m mcp_server.server` (the agent also spawns it automatically via `MultiServerMCPClient`)
- **Exposed Tools**:
  - `search_flights_and_stays` (read-only flight/hotel query with validation)
  - `calculate_trip_budget` (exact cost math, 10% buffer, currency conversion)
  - `save_and_export_itinerary` (safety check: writes only when `confirm=True`)
- **Exposed Resource**: `travel://budget-guidelines` (read-only daily food and transit averages per city)

## RAG Choices & Justification

- **Documents**: 12 curated Markdown travel policy files (visa rules, baggage policies, transport passes, tipping/safety, seasonal costs).
- **Chunk Size & Overlap**: `chunk_size=500`, `chunk_overlap=80` keeps each policy rule focused without cutting sentences in half.
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, ~90 MB, fast on CPU, works offline, free).
- **Vector Database**: ChromaDB (local persistent folder, zero external server setup).
- **Top-k**: `k=4` retrieves enough context for multi-part questions (visa + baggage + transit) without flooding the prompt.

## Example Live Demo Prompt

```text
Plan a 4-day trip from CAI to IST from 2027-02-10 to 2027-02-14 for 2 people under 1200 USD. Check Egyptian visa and cabin baggage rules, calculate the budget, and save it only after asking me.
```

After the agent presents the plan and asks to confirm, reply:
```text
Yes, please confirm and save it as istanbul_trip.json
```

## AI Assistance Declaration

AI assistance was used during development to help structure the project files, draft the 12 travel policy documents, build the Streamlit UI wrapper, and assist with formatting the report and presentation slides. All code, design choices, and test results were reviewed and verified by the team.