# Memory Chatbot — with a Built-In Token Watchdog

LLMs forget everything between calls by default. Ask a question, get an answer, and the next message starts from a blank slate — unless something is feeding the past conversation back in. That's the job LangChain's memory classes do, and it's the foundation of this project. But there's a catch: keep feeding the *entire* transcript back in forever, and eventually the prompt gets too big for the model to accept. This app handles both halves of that problem — remembering, and not remembering *too literally* once things get long.

---

## The two ways this bot can remember

| Approach | Mechanics | Where it shines |
|---|---|---|
| **Verbatim (Buffer)** | Every line of dialogue, kept word-for-word | Quick back-and-forth chats |
| **Condensed (Summary)** | Old exchanges get folded into a running paragraph | Conversations that go on for a while |

A radio toggle lets you pick either one up front. But you don't have to manage the trade-off yourself — leave it on Buffer and the app will hand control over to Summary mode automatically once the conversation gets expensive enough to justify it.

---

## What's actually being tracked, and why it matters

A panel in the sidebar keeps a running tally of token cost. Four things live there:

- **Current spend** — how many tokens the *next* message to the LLM will actually cost. Under Buffer, that's the sum of every message so far. Under Summary, it's just the length of the compressed paragraph, since the raw transcript no longer gets sent once it's been folded in.
- **The model's real ceiling** — `gpt-3.5-turbo` accepts up to 16,385 tokens per call (input and output combined), shown next to the current spend purely as a reference point.
- **A status light** — green, amber, or red, depending on how close the current spend is to this project's own internal warning line (more on that line below — it isn't the model's real limit).
- **A "what you're saving" note** — once Summary mode kicks in, this line tells you what the same conversation would still cost under Buffer, so the benefit of switching is visible rather than assumed.

---

## How the handoff from Buffer to Summary actually works

Every reply in Buffer mode is followed by a check: has the running total crossed the warning line? If so, three things happen in sequence:

1. **A summary gets built immediately.** The existing transcript is compressed right away into an actual paragraph — not left blank until the next exchange forces a recompute.
2. **The toggle updates without delay.** Streamlit widgets don't normally reflect a state change until the next interaction, so a forced rerun (`st.rerun()`) is used to flip the radio button the instant the switch happens, rather than leaving it showing the old mode for one extra turn.
3. **A banner explains what just happened.** So the switch doesn't look like a silent glitch.

This handoff is one-directional. Once history has been compressed into a summary, there's no path back to the original verbatim messages — picking Buffer again manually starts a fresh conversation instead of trying to "decompress" anything.

---

## Ideas and building blocks behind the code

| Idea | What it's doing here |
|---|---|
| `ConversationChain` | The LangChain object tying an LLM and a memory store together |
| `ConversationBufferMemory` | The verbatim memory implementation |
| `ConversationSummaryMemory` | The compressing memory implementation |
| `llm.get_num_tokens()` | How the app measures prompt cost before deciding anything |
| Context window vs. demo threshold | Two different numbers, easy to conflate, kept visually separate here |
| Live memory migration | Swapping a chain's memory type mid-conversation without losing what's already been said |
| `st.session_state` | What keeps the chain and message history intact across Streamlit's constant re-execution |
| `st.rerun()` | Forces that re-execution immediately, instead of waiting for the next click |
| `st.chat_message` / `st.chat_input` | Streamlit's ready-made chat bubble and input components |

---

## Project layout

```
chatbot-memory/
├── app.py        ← the Streamlit front end: chat UI, sidebar, switch logic
├── chatbot.py    ← the LangChain back end: chains, token math, migration helper
└── requirements.txt
```

---

## Getting it running

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
streamlit run app.py
```

---

## Tracing a message through the system

```
You choose a memory mode
       ↓
chatbot.py spins up a ConversationChain wired to that memory type
       ↓
You send a message
       ↓
chat(chain, message) runs chain.predict(input=message)
   ├── the memory object injects history (or summary) into the prompt
   ├── the LLM responds
   └── the memory object updates — appends a message, or refreshes the summary
       ↓
app.py asks: how many tokens would the *next* call cost?
       ↓
  Below the warning line?              At or past it?
       ↓                                     ↓
 sidebar updates, reply is shown      chatbot.py compresses everything into
                                       a real summary right away, the chain
                                       is swapped out, and st.rerun() syncs
                                       the toggle instantly
```

---

## A few things worth trying out

- Ask for something with a long expected answer — *"explain photosynthesis in about 400 words"* — to push the token count up fast and watch the switch happen in just one or two turns instead of ten.
- Send a few shorter messages first and watch the status light move green → amber → red, then drop straight back to green the moment the switch fires. That reset is the entire point of the feature.
- Once you're in Summary mode, check the "what you're saving" line — it tells you exactly how many tokens Buffer mode would still be carrying for the same conversation.
- Open **View memory** to see the raw difference: a list of every message under Buffer, versus a single paragraph under Summary.
- Mention something specific early on (your name, a preference) and ask the bot to recall it a few messages later — then again after an automatic switch — to see whether the compression actually holds onto it.

---

## Screenshots

<img width="1378" height="838" alt="Screenshot 2026-06-20 at 1 51 13 PM" src="https://github.com/user-attachments/assets/f0d5afa9-14d1-4907-85d8-5371b4e516c2" />
<img width="1378" height="838" alt="Screenshot 2026-06-20 at 1 53 17 PM" src="https://github.com/user-attachments/assets/b1418513-1206-44cf-a6f8-eba8a75537cc" />
<img width="404" height="566" alt="Screenshot 2026-06-20 at 1 53 30 PM" src="https://github.com/user-attachments/assets/1fa39ba1-5f00-4b7c-88cc-f9d3e89398a4" />