"""A local stand-in for the two OpenAI services the monitor uses. It follows their documentation
(read 2026-12-23) and refuses what they refuse, but it is not the real thing.

    python tests/fake_openai.py 9100      then set OPENAI_BASE_URL=http://127.0.0.1:9100/v1 and any OPENAI_API_KEY
"""
import asyncio
import base64
import json
import sys

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

SCRIPT = "please do not shoot take all the money from the register and go".split()


def create_app(state: dict | None = None) -> FastAPI:
    """state: chat (requests seen), audio (samples per turn), drop_after / fail_turn / refuse (faults to play)."""
    state = state if state is not None else {}
    state.setdefault("chat", []), state.setdefault("turns", []), state.setdefault("sessions", [])
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        state["chat"].append(body)
        if state.get("refuse"):
            key = request.headers["authorization"].removeprefix("Bearer ")
            return JSONResponse({"error": {"message": f"Incorrect API key provided: {key[:6]}***{key[-4:]}.",
                                           "type": "invalid_request_error", "code": "invalid_api_key"}}, 401)
        if "max_tokens" in body or (body["model"].startswith("gpt-6") and body.get("reasoning_effort") != "none"):
            return JSONResponse({"error": {"message": "Unsupported parameter"}}, 400)
        shot = "shoot" in body["messages"][-1]["content"]
        text = "YES - explicit plea not to shoot." if shot else "NO - nothing threatening."
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}

    @app.websocket("/v1/realtime")
    async def realtime(ws: WebSocket):
        if ws.query_params.get("intent") != "transcription" or state.get("refuse"):
            return await ws.close(1008)
        await ws.accept()
        await ws.send_json({"type": "session.created"})
        samples, said, text = 0, 0, []

        async def send(kind, item, **more):
            await ws.send_json({"type": f"conversation.item.input_audio_transcription.{kind}", "item_id": item,
                                "content_index": 0, **more})
        try:
            while True:
                m = json.loads(await ws.receive_text())
                item = f"item_{len(state['turns'])}"
                if m["type"] == "session.update":
                    audio = m["session"]["audio"]["input"]
                    if audio["turn_detection"] is not None or "language" in audio["transcription"]:
                        await ws.send_json({"type": "error", "error": {"message": "unsupported session"}})
                        continue
                    state["sessions"].append(audio)
                    await ws.send_json({"type": "session.updated"})
                elif m["type"] == "input_audio_buffer.append":
                    samples += len(base64.b64decode(m["audio"])) // 2
                    if len(text) < samples // 24000:  # a word per second, while the audio still comes in
                        text.append(SCRIPT[said % len(SCRIPT)])
                        said += 1
                        await send("delta", item, delta=(" " if len(text) > 1 else "") + text[-1])
                elif m["type"] == "input_audio_buffer.commit":
                    state["turns"].append(samples)
                    await ws.send_json({"type": "input_audio_buffer.committed", "item_id": item})
                    if len(state["turns"]) == state.get("drop_after"):
                        return await ws.close(1011)
                    if len(state["turns"]) == state.get("fail_turn"):
                        await send("failed", item, error={"message": "model overloaded"})
                    else:
                        await asyncio.sleep(0.05)
                        await send("completed", item, transcript=" ".join(text))
                    samples, text = 0, []
        except (WebSocketDisconnect, RuntimeError):
            pass
    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
