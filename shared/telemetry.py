"""Tracing: follow one request from the web server, through the queue, into a
worker and out to the AI services, and see where the time went.

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set (docker-compose.yml points it at
Jaeger: open http://127.0.0.1:16686 to see the traces). When it is off, every
call here costs next to nothing.

    setup_tracing("cinemorph-api")              # once, when a program starts
    with tracer.start_as_current_span("director round"): ...
    message = {"job_id": ..., "trace": trace_context()}       # the web server, into the queue
    with tracer.start_as_current_span("round", context=continue_trace(message["trace"])): ...  # the worker
"""

import os

from opentelemetry import propagate, trace

tracer = trace.get_tracer("cinemorph")
_enabled = False


def setup_tracing(service_name: str) -> bool:
    """Send spans to the OTLP address in OTEL_EXPORTER_OTLP_ENDPOINT. False if it is not set."""
    global _enabled
    if _enabled or not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return _enabled
    # Imported here: a program without tracing never loads them.
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    HTTPXClientInstrumentor().instrument()  # every call to OpenAI, Cloudflare and Kie.ai gets a span
    _enabled = True
    return True


def tracing_enabled() -> bool:
    return _enabled


def trace_context() -> dict:
    """The current trace, as a small dict that can travel inside a queue message."""
    carrier: dict = {}
    propagate.inject(carrier)
    return carrier


def continue_trace(carrier: dict | None):
    """The trace a queue message came from, to start the worker's span inside it."""
    return propagate.extract(carrier or {})
