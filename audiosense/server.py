"""Dashboard web server. Listens on this computer only."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import contexts, system_prompt

WEB = Path(__file__).resolve().parent / "web"
CLIENT_QUEUE = 2000
SPARE_DISK = 500_000_000  # bytes to leave free when a video is dropped


class Page:
    """What the dashboard shows when no video is open: replaced as a whole when it changes."""

    def __init__(self, data: dict):
        self.data = data

    def update(self, data: dict) -> None:
        self.data = data


class Hub:
    """What the browsers see: one page at a time, either a Page or a Session."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[asyncio.Queue] = set()
        self.page = Page({"type": "home"})
        self.media: tuple[int, Path | None] = (0, None)  # number and path of the replayed file

    def show(self, page) -> None:
        self.page = page  # every open socket notices and goes on with this one

    def publish(self, message) -> None:
        """Called from any thread."""
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._fan_out, message)

    def _fan_out(self, message) -> None:
        for q in list(self.clients):
            if q.full():
                self.clients.discard(q)  # too slow: the browser reconnects and gets a fresh snapshot
                while not q.empty():
                    q.get_nowait()
                q.put_nowait(None)
            else:
                q.put_nowait(message)


async def send(ws: WebSocket, m) -> None:
    await (ws.send_bytes(m) if isinstance(m, bytes) else ws.send_text(m))


async def send_page(ws: WebSocket, page: Page, current) -> None:
    sent = None
    while current():
        if page.data is not sent:
            sent = page.data
            await ws.send_json(sent)
        await asyncio.sleep(0.1)


async def replay(ws: WebSocket, history: list, current) -> None:
    """All messages from the start, then new ones as they come."""
    i = 0
    while current():
        while i < len(history):
            await send(ws, history[i])
            i += 1
        await asyncio.sleep(0.05)


async def follow(ws: WebSocket, hub: Hub, session, current) -> bool:
    """The present state, then live messages. False if this browser is too slow."""
    q: asyncio.Queue = asyncio.Queue(CLIENT_QUEUE)
    snapshot, audio = session.snapshot(), list(session.raw_audio)
    hub.clients.add(q)
    try:
        await ws.send_json(snapshot)
        for frame in audio:
            await ws.send_bytes(frame)
        while current():
            try:
                message = await asyncio.wait_for(q.get(), 0.2)
            except asyncio.TimeoutError:
                continue
            if message is None:
                return False
            await send(ws, message)
        return True
    finally:
        hub.clients.discard(q)


def create_app(runner, port: int) -> FastAPI:
    """runner is the App whose orders come from the dashboard."""
    hub = runner.hub
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Audio goes out and files and folder paths come in: refuse other sites, also via DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    @app.websocket("/ws")
    async def stream(ws: WebSocket):
        if ws.headers.get("origin") not in origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        hub.loop = asyncio.get_running_loop()

        async def until_closed():
            try:
                while True:
                    await ws.receive_text()
            except (WebSocketDisconnect, RuntimeError):
                pass
        closed = asyncio.create_task(until_closed())
        try:
            while not closed.done():
                page = hub.page
                current = lambda: hub.page is page and not closed.done()
                if isinstance(page, Page):
                    await send_page(ws, page, current)
                elif page.media:
                    await replay(ws, page.history, current)
                elif not await follow(ws, hub, page, current):
                    await ws.close()
                    return
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            closed.cancel()

    def own(request: Request) -> None:
        """Orders can cost money and name files: accept them from the dashboard only, not from other sites."""
        if request.headers.get("origin") not in origins:
            raise HTTPException(403)

    async def order(request: Request) -> dict:
        own(request)
        try:
            wanted = await request.json()
        except ValueError:
            wanted = None
        if not isinstance(wanted, dict):
            raise HTTPException(400)
        return wanted

    async def obey(action, *args) -> dict:
        try:
            return await asyncio.to_thread(action, *args) or {"ok": True}
        except ValueError as e:
            raise HTTPException(409, str(e))
        except OSError as e:
            raise HTTPException(409, f"{type(e).__name__}: {e.strerror or e}")

    @app.post("/start")
    async def start(request: Request):
        return await obey(runner.start, await order(request))

    @app.post("/stop")
    async def stop_run(request: Request):
        await order(request)
        return await obey(runner.stop_run)

    @app.post("/hold")
    async def hold(request: Request):
        return await obey(runner.hold, (await order(request)).get("on"))

    @app.post("/llm")
    async def llm(request: Request):
        return await obey(runner.switch_llm, (await order(request)).get("llm"))

    @app.post("/home")
    async def home(request: Request):
        await order(request)
        return await obey(runner.go_home)

    @app.post("/upload")
    async def upload(request: Request):
        """The dropped file is the body of the request, so it is never held in memory as a whole."""
        own(request)
        name = unquote(request.headers.get("x-file-name", ""))
        target = (await obey(lambda: {"path": runner.upload_target(name)}))["path"]
        try:
            if int(request.headers.get("content-length") or 0) + SPARE_DISK > shutil.disk_usage(target.parent).free:
                raise HTTPException(409, "There is not enough free disk space for a copy of this video.")
            with target.open("wb") as f:
                async for chunk in request.stream():
                    await asyncio.to_thread(f.write, chunk)
            return await obey(runner.open_upload, target, name)
        except BaseException:  # also when the browser goes away half way
            target.unlink(missing_ok=True)
            raise

    @app.post("/folder/pick")
    async def pick(request: Request):
        await order(request)
        return await obey(lambda: {"folder": runner.pick_folder()})

    @app.post("/folder/check")
    async def check(request: Request):
        return await obey(runner.check_folder, str((await order(request)).get("folder", "")))

    @app.post("/batch")
    async def batch(request: Request):
        wanted = await order(request)
        return await obey(runner.start_batch, wanted, wanted.get("plan"))

    @app.post("/batch/stop")
    async def stop(request: Request):
        await order(request)
        return await obey(runner.stop_batch)

    @app.get("/media/{number}")
    def media(number: int):
        n, path = hub.media
        return FileResponse(path) if path and n == number else Response(status_code=404)

    @app.get("/policy/{context}")
    def policy(context: str):
        """The text as the verdict model gets it."""
        return Response(system_prompt(context) if context in contexts() else "No such policy.", media_type="text/plain; charset=utf-8",
                        status_code=200 if context in contexts() else 404)

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app
