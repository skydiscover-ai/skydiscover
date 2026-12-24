"""Launch SGLang's HTTP server with a /collective_rpc route that swaps into its schedulers."""

import asyncio
import importlib.util
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import sglang_ext
from .swap import IDLE_S, RPC_S

ROUTES = tuple(method.removeprefix("hotswap_") for method in sglang_ext.METHODS)
ARGS = {"apply": ("path",), "apply_tree": ("overlay",)}  # /collective_rpc's args, by name
BUSY_POLL_S = 0.5


class Rpc:
    """The server side of SGLang's RPC socket, which launch_server's HTTP process never binds."""

    def __init__(self):
        self.socket = None
        self.calls = itertools.count()
        self.pool = ThreadPoolExecutor(max_workers=1)  # zmq sockets are not thread-safe
        self.lock = asyncio.Lock()

    def init_tokenizer_manager(self, server_args, port_args):
        """SGLang's init_tokenizer_manager, after binding the RPC socket as Engine.__init__ does."""
        import zmq
        from sglang.srt.entrypoints.engine import init_tokenizer_manager
        from sglang.srt.utils.network import get_zmq_socket

        self.socket = get_zmq_socket(zmq.Context(2), zmq.DEALER, port_args.rpc_ipc_name, True)
        return init_tokenizer_manager(server_args, port_args)

    async def run(self, name: str, params: dict) -> tuple[int, list]:
        """Run hotswap_<name> on every rank, retrying while busy; (HTTP status, results)."""
        loop = asyncio.get_running_loop()
        async with self.lock:
            deadline = time.monotonic() + IDLE_S
            while True:
                ok, results = await loop.run_in_executor(
                    self.pool, self.call, f"hotswap_{name}", params
                )
                busy = any(r.get("busy") for r in results)
                if not busy or time.monotonic() > deadline:
                    break
                await asyncio.sleep(BUSY_POLL_S)
        return (503 if busy else 200 if ok else 500), results

    def call(self, method: str, params: dict) -> tuple[bool, list]:
        """One RPC: (whether every rank succeeded, one result per rank)."""
        from sglang.srt.managers.io_struct import RpcReqInput, sock_recv, sock_send

        call = next(self.calls)
        sock_send(self.socket, RpcReqInput(method=method, parameters={**params, "call": call}))
        deadline = time.monotonic() + RPC_S
        while (left := deadline - time.monotonic()) > 0 and self.socket.poll(int(left * 1000) + 1):
            reply = _reply(sock_recv(self.socket), call)
            if reply is not None:
                return reply
        raise TimeoutError(f"{method}: no reply within {RPC_S} s")


def _reply(output, call: int) -> tuple[bool, list] | None:
    """The reply to `call` from an RpcReqOutput, or None for a late reply to an earlier call."""
    try:
        body = json.loads(output.message)
    except (TypeError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("call") != call:
        return None
    return output.success, body["results"]


def collective_params(body: dict) -> tuple[str, dict]:
    """The route name and parameters of a /collective_rpc body, as vLLM's takes it."""
    name = body["method"].removeprefix("hotswap_")
    names, args = ARGS.get(name, ()), body.get("args") or []
    if name not in ROUTES or len(args) != len(names):
        raise ValueError(f"no hotswap method {body['method']}({', '.join(map(repr, args))})")
    return name, dict(zip(names, args))


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if {"-h", "--help"} & set(argv):
        print(__doc__)
        if importlib.util.find_spec("sglang") is None:
            return  # else SGLang's parser lists its server args below
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from sglang.srt.entrypoints import http_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    rpc = Rpc()

    async def collective_rpc(request: Request):
        try:
            name, params = collective_params(await request.json())
        except (KeyError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        status, results = await rpc.run(name, params)
        return JSONResponse({"results": results}, status_code=status)

    load_plugins()
    server_args = prepare_server_args(argv)
    server_args.resolve_once()  # as sglang.launch_server.run_server does before launch_server
    http_server.app.add_api_route("/collective_rpc", collective_rpc, methods=["POST"])
    try:
        http_server.launch_server(
            server_args,
            init_tokenizer_manager_func=rpc.init_tokenizer_manager,
            run_scheduler_process_func=sglang_ext.run_scheduler_process,
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
