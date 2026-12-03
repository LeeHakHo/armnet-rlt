"""One gRPC port for a run: ``armnet_rlt.RemotePolicy`` calls go to the policy server,
all others to the learner. Calls are relayed as raw byte streams with metadata,
deadline, status and trailers."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any


POLICY_SERVICE = "armnet_rlt.RemotePolicy"
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
MAX_TIMEOUT_S = 365 * 24 * 3600.0
# Seconds an upstream call may run after its caller is gone, to deliver what it was sent.
CANCEL_GRACE_S = 30.0
UPSTREAM_OPTIONS = (
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.enable_retries", 0),
    ("grpc.initial_reconnect_backoff_ms", 100),
    ("grpc.min_reconnect_backoff_ms", 100),
    ("grpc.max_reconnect_backoff_ms", 1000),
)
SERVER_OPTIONS = (
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    # A second front on the port fails to bind.
    ("grpc.so_reuseport", 0),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.min_ping_interval_without_data_ms", 20_000),
    ("grpc.http2.max_ping_strikes", 0),
)


def _forwarded(metadata: Any) -> list[tuple[str, Any]]:
    return [
        (key, value)
        for key, value in (metadata or ())
        if not key.startswith((":", "grpc-")) and key not in {"user-agent", "te", "content-type"}
    ]


def _timeout(context: Any) -> float | None:
    """The caller's deadline as a timeout; None for a call without one (gRPC reports
    about 9.2e18 s remaining)."""
    remaining = context.time_remaining()
    return None if remaining is None or remaining > MAX_TIMEOUT_S else remaining


def _until_caller_ends(requests: Iterator[bytes]) -> Iterator[bytes]:
    """The caller's messages; a caller that goes away ends the stream (half-close)
    instead of failing the upstream call."""
    try:
        yield from requests
    except Exception:
        return


def _cancel_later(call: Any) -> None:
    import threading

    timer = threading.Timer(CANCEL_GRACE_S, call.cancel)
    timer.daemon = True
    timer.start()


class _Router:
    """Generic handler that relays each call to its upstream channel."""

    def __init__(self, grpc: Any, learner: Any, policy: Any, token: str) -> None:
        self._grpc = grpc
        self._learner = learner
        self._policy = policy
        self._expected = f"Bearer {token}" if token else ""

    def upstream(self, method: str) -> Any:
        return self._policy if method.startswith(f"/{POLICY_SERVICE}/") else self._learner

    def service(self, details: Any) -> Any:
        grpc = self._grpc
        method = details.method
        channel = self.upstream(method)
        expected = self._expected

        def relay(requests: Iterator[bytes], context: Any) -> Iterator[bytes]:
            metadata = context.invocation_metadata()
            if expected and dict(metadata or ()).get("authorization") != expected:
                context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid or missing auth token")
            call = channel.stream_stream(method)(
                _until_caller_ends(requests),
                metadata=_forwarded(metadata),
                timeout=_timeout(context),
            )
            context.add_callback(lambda: _cancel_later(call))
            try:
                yield from call
                context.set_trailing_metadata(_forwarded(call.trailing_metadata()))
            except grpc.RpcError as exc:
                context.set_trailing_metadata(_forwarded(exc.trailing_metadata()))
                context.abort(exc.code(), exc.details() or "")

        return grpc.stream_stream_rpc_method_handler(relay)


@contextmanager
def serve_front(
    *,
    bind: str,
    learner: str,
    policy: str,
    auth_token: str = "",
    tls_cert_path: str = "",
    tls_key_path: str = "",
    max_workers: int = 32,
) -> Iterator[Any]:
    """Serve on ``bind`` until exit, relaying to ``learner`` and ``policy`` (``host:port``)."""
    import grpc

    if bool(tls_cert_path) != bool(tls_key_path):
        raise ValueError("tls_cert_path and tls_key_path must be set together")
    learner_channel = grpc.insecure_channel(learner, UPSTREAM_OPTIONS)
    policy_channel = grpc.insecure_channel(policy, UPSTREAM_OPTIONS)
    router = _Router(grpc, learner_channel, policy_channel, auth_token)

    class Handler(grpc.GenericRpcHandler):
        def service(self, details: Any) -> Any:
            return router.service(details)

    server = grpc.server(ThreadPoolExecutor(max_workers=max_workers), options=SERVER_OPTIONS)
    server.add_generic_rpc_handlers((Handler(),))
    try:
        if tls_cert_path:
            credentials = grpc.ssl_server_credentials(
                ((Path(tls_key_path).read_bytes(), Path(tls_cert_path).read_bytes()),)
            )
            bound = server.add_secure_port(bind, credentials)
        else:
            bound = server.add_insecure_port(bind)
    except RuntimeError:
        bound = 0
    if bound == 0:
        learner_channel.close()
        policy_channel.close()
        raise RuntimeError(f"could not bind the front to {bind}")
    server.start()
    server.bound_port = bound
    try:
        yield server
    finally:
        server.stop(grace=2)
        learner_channel.close()
        policy_channel.close()
