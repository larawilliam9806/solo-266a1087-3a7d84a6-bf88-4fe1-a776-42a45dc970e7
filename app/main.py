"""FastAPI 入口：会合服务 HTTP 接口。

接口一览
========

``POST /checkin``   进程报到（重复报到沿用原租约，不续租）
``POST /renew``     续租（过期租约返回 410，不可恢复）
``POST /leave``     退出已失效的旧轮，回到候补池重新申请
``POST /wait``      等组长轮询：凑齐人数后返回轮次号、固定成员名单和 rank
``GET  /status``    观测当前状态（不含租约回收副作用）
``GET  /healthz``   容器健康检查
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Settings, load_settings
from .models import CheckinRequest, LeaveRequest, RenewRequest, WaitRequest
from .store import RendezvousError, RendezvousStore, WaitAborted

logger = logging.getLogger("rendezvous.main")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

#: 长轮询期间检查连接是否断开的间隔（秒）
DISCONNECT_POLL_INTERVAL = 0.1


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    store = RendezvousStore(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await store.start_reaper()
        app.state.store = store
        try:
            yield
        finally:
            await store.stop_reaper()

    app = FastAPI(
        title="多机训练会合服务",
        version="1.0.0",
        description="基于租约的训练进程会合（rendezvous）服务：报到、等组、轮次失效与重组。",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.settings = settings

    @app.exception_handler(RendezvousError)
    async def rendezvous_error_handler(request: Request, exc: RendezvousError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "message": str(exc)},
        )

    @app.post("/checkin")
    async def checkin(body: CheckinRequest):
        return await store.checkin(body.instance_id, body.address)

    @app.post("/renew")
    async def renew(body: RenewRequest):
        return await store.renew(body.lease_id)

    @app.post("/leave")
    async def leave(body: LeaveRequest):
        return await store.leave(body.lease_id)

    @app.post("/wait")
    async def wait(body: WaitRequest, request: Request):
        timeout = body.timeout if body.timeout is not None else settings.default_wait
        timeout = min(max(timeout, 0.1), settings.max_wait)
        wait_task = asyncio.create_task(
            store.wait_for_group(body.lease_id, body.last_round_id, timeout)
        )
        try:
            # 长轮询期间留意连接是否断开：收到断开通知立即取消本次等待，
            # 释放该租约的等组登记，使同一有效租约可以重新发起等组。
            while not wait_task.done():
                await asyncio.wait({wait_task}, timeout=DISCONNECT_POLL_INTERVAL)
                if wait_task.done():
                    break
                if await request.is_disconnected():
                    logger.info(
                        "等组请求连接已断开，释放本次等待: lease=%s", body.lease_id
                    )
                    wait_task.cancel()
                    with contextlib.suppress(BaseException):
                        await wait_task
                    raise WaitAborted("客户端连接已断开，本次等组登记已释放")
            return wait_task.result()
        finally:
            if not wait_task.done():
                wait_task.cancel()
            with contextlib.suppress(BaseException):
                await wait_task

    @app.get("/status")
    async def status():
        return store.snapshot()

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app


app = create_app()
