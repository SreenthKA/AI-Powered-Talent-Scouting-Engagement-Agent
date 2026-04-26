# Groq Llama API Setup

This project uses **Groq Llama** for the conversational recruiting agent.

## 1. Get a Free API Key

Create a free Groq API key here:

https://console.groq.com/keys

Steps:
1. Sign in with Google.  
2. Click **Create API Key**.
3. Copy the generated key.

---

## 2. Add the API Key

Copy:

```bash
copy .env.example .env
```

Open `.env` and add your key:

```env
GROQ_API_KEY=gsk_your_key_here
```

API key is read from:

```text
.env
```

Used in:

```text
src/llm_client.py
```

---

## 3. Verify the LLM Is Working

Start the app:

```bash
python -m webapp.app
```

Check health endpoint:

```bash
curl http://127.0.0.1:5000/healthz
```

Expected response:

```json
{
 "llm": {
   "provider": "groq",
   "model": "llama-3.3-70b-versatile",
   "available": "yes"
 }
}
```

If:

```json
"available":"yes"
```

LLM is working.

If:

```json
"available":"no"
```

Check:
- API key in `.env`
- Restart the app after adding key

You can also verify inside the chat UI:
- agent responses should be contextual
- candidate replies should influence follow-up questions
- responses should not look rule-based