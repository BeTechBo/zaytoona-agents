# Zaytoona agents

Three AI agents run customer service for a small learning center, in Egyptian Arabic and English, by text or voice. They hand the customer to each other in one conversation, and the page shows every step they take.

**Live demo:** _add your link here_

The learning center, its courses and its prices are made up for this project.

## How it works

```mermaid
flowchart LR
  C[Customer] --> R[Reception]
  R -->|questions| A[Course advisor]
  R -->|bookings| G[Registration]
  A <--> G
  A --> K[(Knowledge base)]
  G --> T[(Timetable and seats)]
  R & A & G -.->|chat memory| D[(PostgreSQL)]
```

- **Reception** finds out what the customer needs and passes them on.
- **Course advisor** searches the knowledge base before answering.
- **Registration** checks seats and books or cancels free trial classes.

A handoff is a tool call. When an agent calls `transfer_to_registration`, the next model call uses registration's instructions and tools, with the same chat history.

## Decisions worth knowing

- **Important rules are in code, not in prompts.** The model can't book a class until the customer has sent another message after seeing the details. It also can't use another agent's tools.
- **The last seat goes to one person.** Bookings for the same class take turns inside a database transaction. A test sends 20 confirmations for one seat at the same moment, ten times.
- **Built for serverless.** Every message may reach a different copy of the app, so chats, bookings and limits are kept in PostgreSQL. If the database can't be reached, the app uses its own memory for a minute and then tries again.
- **Each agent has its own voice.** Speak to the page and it answers aloud, so you can hear a handoff. The speech address accepts only text that our agents wrote, so nobody can use it for anything else.
- **Two real versions of the page.** `/` is in English and `/ar` is in Egyptian Arabic, laid out from right to left. The server sends facts and short codes, and `app/static/words.js` turns them into sentences, so errors and agents' steps are translated too.
- **Little personal data.** The agents ask only for a first name. Chats and bookings are deleted after 24 hours of inactivity, and visitor addresses are scrambled before they are counted.
- **No agent framework.** The loop is short enough to read in one sitting: see `app/agents.py`.
- **Simple search first.** The knowledge base is small, so search matches short letter sequences, in plain Python, and needs no embedding model. Matching whole words, and combining the two, did no better on the test questions.
- **Limits for a public demo.** There are caps per visitor and per day, a maximum message length, and a limit on model calls per message.

## Results

**Search**, on 40 questions written for this project (24 Arabic, 16 English). The right page was in the top three results:

| Method | All | Arabic | English |
|---|---|---|---|
| Whole words | 75.0% | 79.2% | 68.8% |
| Combined | 80.0% | 83.3% | 75.0% |
| **Letter sequences (used)** | **85.0%** | **83.3%** | **87.5%** |

The same questions were used to choose the method, so expect somewhat lower results on new ones. In the app, the agent writes the search words itself, which this table does not measure.

**Full conversations:** _run `python -m evals.run_agents --repeat 3` and add the pass rate, model and date here._ The 20 scenarios check which agent answered, which tools it used, the facts it gave, and that nothing is booked without a yes.

## Run it on your computer

You need Python 3.12 or newer (built and tested on 3.13) and an API key. A Gemini key from [Google AI Studio](https://aistudio.google.com/apikey) works with the default settings.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. On Mac or Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env            # Windows. On Mac or Linux: cp .env.example .env
# Open .env and add your key after LLM_API_KEY=
uvicorn app.main:app --reload
```

Open http://localhost:8000.

To use another provider with an OpenAI-style API, change `LLM_BASE_URL` and `LLM_MODEL` in `.env`.

## Test it

```bash
python -m pytest                  # free, uses a scripted model. Set TEST_DATABASE_URL to include PostgreSQL
python -m evals.run_retrieval     # free
python -m evals.run_agents        # uses your API key from .env
```

## Put it online with Supabase and Vercel

1. **Supabase:** create a project, open the **SQL Editor**, paste `sql/schema.sql` and run it.
2. **Supabase:** click **Connect**, choose the **Transaction pooler** (port 6543) and copy the connection string. Put your database password in it.
3. **Vercel:** import this repository. It detects FastAPI.
4. **Vercel:** add these environment variables, then deploy:
   - `LLM_API_KEY`: your Gemini key
   - `DATABASE_URL`: the string from step 2
   - `CRON_SECRET`: any random text of at least 16 characters
5. Open `/health` on your new address. `model_ready` and `database_configured` should both be `true`.

`vercel.json` runs the app in Frankfurt, so create the Supabase project there too, or change `regions`. It also runs `/api/cleanup` four times a day. It deletes old demo data, which also keeps a free Supabase project active. If the database stops answering, the cron job fails, and you can see that in Vercel's logs.

The `Dockerfile` runs the same app on any host that accepts containers.

## Limits

- The timetable is a file, so changing classes needs a new deployment.
- For voice input, the page records up to 25 seconds and the AI model writes it down. It's one turn at a time, not a live call.
- Spoken replies need a Gemini key and count towards its limits. When the speech model doesn't answer, the browser's own voice is used.
- Messages and recordings go to the AI provider, which may keep them. The page asks visitors not to enter personal details.
- The 20 test scenarios check key facts and actions. They don't judge how natural the Arabic sounds.
