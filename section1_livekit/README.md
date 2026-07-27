# Section 1 — LiveKit Agents (Real-time Voice AI)

## Setup

```bash
cd section1_livekit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your keys
```

## Run — offline/simulated tool-call test (fastest, only needs OPENAI_API_KEY)

```bash
python test_agent.py
```

This uses `AgentSession.run(user_input=...)`, LiveKit's own text-mode
testing harness, to drive three turns and print every event (messages,
`function_call`, `function_call_output`). It proves the LLM actually
invokes `get_order_status` and `request_refund` mid-conversation. See
`transcript_example.txt` for an example of what the output looks like.

## Run — real voice agent (needs LiveKit Cloud/self-hosted + Deepgram + OpenAI keys)

```bash
python session.py dev      # connect via LiveKit Agents Playground or a SIP/room client
```

## What's implemented

Split into four files with a single responsibility each, per the
architecture requirement (Agent / Tools / Session / Configuration):

- `config.py` — `AgentConfig`: model/voice choices (STT model, LLM
  model, TTS voice, persona name), loaded from env via `.env`.
- `tools.py` — `OrdersBackend` (mock orders store + simulated refund
  service with an injected transient-failure path) and pure formatting
  helpers, independent of the LiveKit runtime so they're unit-testable
  on their own (see `test_tools.py`).
- `agent.py` — `FoodDeliverySupportAgent(Agent)`, the "Nour from Yalla
  Eats" persona plus two tools:
  - `get_order_status(order_id)` — required tool, looks up the mock
    order table via `OrdersBackend`.
  - `request_refund(order_id, reason)` — bonus second tool,
    demonstrates a tool-call **failure path**: unknown orders return a
    structured `"ERROR: ..."` string instead of raising, and a
    simulated transient backend failure (`RefundServiceError`) is
    caught and turned into a safe fallback message rather than
    crashing the session.
- `session.py` — the *only* file that imports a vendor plugin
  (Deepgram/OpenAI/Silero). `build_voice_session()` wires providers
  into `AgentSession`; `entrypoint()` is the LiveKit worker entrypoint,
  wrapped in a try/except that logs loudly on startup failure instead
  of failing silently.
- `test_agent.py` — simulated session using the framework's built-in
  `session.run()` test harness (text turns, no audio/room needed).
- `test_tools.py` — 4 unit tests on the tool logic, no LiveKit/API key
  required; run with `pytest test_tools.py -q`.

## Write-up: extending to barge-in + a second tool safely

**Barge-in / interruption handling.** `AgentSession` already turns on
VAD-based interruption by default once a `vad=` is configured (e.g.
`silero.VAD.load()`): if the user starts speaking while the agent's TTS
is playing, the session cancels the in-flight generation/playback and
starts a new turn. To make this robust I'd tune three things:
1. **Turn detection sensitivity** — use LiveKit's turn-detector model
   (`livekit-plugins-turn-detector`, multilingual) instead of pure
   VAD-silence timeout, so a user saying "mm-hmm" doesn't wrongly
   count as a full turn/interruption while a genuine "wait, actually—"
   does.
2. **Tool-call-in-flight interruptions** — if the user barges in while
   a `function_tool` call is still running (e.g. the refund service is
   slow), I would *not* cancel the tool call itself (it may have
   side effects, like actually issuing a refund), only cancel the TTS
   playback of the *previous* response. The tool's result would still
   be appended to chat context so the next LLM turn has it available.
3. **Resume/state handling** — persist partial transcript state via
   `session.chat_ctx` so an interrupted response isn't fully lost, and
   the agent can say "sorry, you were saying?" instead of just going
   silent.

**Adding a second tool safely (schema + error handling).** This is
exactly what `request_refund` demonstrates above:
- **Schema**: the function signature + docstring *is* the schema
  (`livekit-agents` builds the tool spec from type hints + the
  Google-style docstring), so `order_id: str` and `reason: str` become
  required string parameters the LLM must supply — no separate JSON
  schema file to keep in sync.
- **Error handling contract**: a tool should never let an exception
  propagate up into the session (that would kill the whole
  conversation). Instead:
  - Validate input first (e.g. "order not found") and return a plain
    string result the LLM can relay conversationally.
  - Wrap external calls (payment/refund service) in `try/except` and
    return a clearly-prefixed failure string (`"ERROR: ..."`) or a
    dedicated result type, so the *instructions* can tell the model
    what to do on failure ("apologize and ask them to check the order
    number").
  - For anything genuinely destructive/irreversible (charging money,
    canceling an order), add a confirmation turn: have the tool return
    a "please confirm" message and require a second explicit user
    utterance before calling a second, "commit" tool — never fire
    irreversible side effects directly off of one ambiguous user turn.

## Task 1.2 (bonus) — swapping a pipeline component

Because `build_voice_session()` is the single seam between the agent
and its providers, swapping (say) Deepgram STT for LiveKit's hosted
inference gateway, or OpenAI TTS for Cartesia, is a same-shape change:

```python
# Before (Task 1.1, direct provider keys):
from livekit.plugins import deepgram, openai, silero

session = AgentSession(
    vad=silero.VAD.load(),
    stt=deepgram.STT(model="nova-3"),
    llm=openai.LLM(model="gpt-4o-mini"),
    tts=openai.TTS(voice="alloy"),
)

# After (swap STT -> LiveKit Inference gateway, TTS -> Cartesia):
from livekit.agents import inference
from livekit.plugins import cartesia, silero

session = AgentSession(
    vad=silero.VAD.load(),
    stt=inference.STT("deepgram/nova-3", language="multi"),
    llm=openai.LLM(model="gpt-4o-mini"),
    tts=cartesia.TTS(model="sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
)
```

Nothing in `FoodDeliverySupportAgent`, its tools, `entrypoint()`, or
`test_agent.py` changes — they only ever interact with `AgentSession`
and `RunContext`, never a provider class directly. That decoupling is
the whole point of the `Agent`/`AgentSession` split in this SDK.
