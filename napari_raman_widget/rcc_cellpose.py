"""Full-field Cellpose client and standalone RCC worker (run this file on a GPU node)."""
import argparse
import hashlib
import hmac
import json
import math
import os
from importlib.metadata import version
from pathlib import Path
import secrets
import socket
import socketserver

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
        return result.hexdigest()


def send_line(stream, message):
    stream.write(json.dumps(message).encode() + b"\n")
    stream.flush()


def read_line(stream):
    line = stream.readline(16385)
    if not line.endswith(b"\n") or len(line) > 16384:
        raise ValueError("Invalid GPU worker response or disconnected tunnel")
    return json.loads(line)


def read_array(stream, shape, dtype):
    dtype = np.dtype(dtype)
    if len(shape) not in (2, 3) or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("Expected positive YX or ZYX dimensions")
    size = math.prod(shape) * dtype.itemsize
    if dtype.kind not in "uif" or size > 2**31:
        raise ValueError("Unsupported stack size or pixel type")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Incomplete stack transfer")
    return np.frombuffer(data, dtype).reshape(shape).copy()


def remote_masks(stack, model, kwargs, port, token, phase):
    weights = Path(model).expanduser()
    if not weights.is_file():
        weights = Path.home() / ".cellpose" / "models" / model
    if not weights.is_file():
        raise ValueError("Choose the actual local LD model weights for RCC comparison")
    phase("Verifying weights and connecting to RCC")
    stack = np.ascontiguousarray(stack)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn:
        conn.settimeout(7200)
        with conn.makefile("rwb") as stream:
            send_line(stream, dict(token=token, weights=digest(weights),
                                   version=version("cellpose"), shape=list(stack.shape),
                                   dtype=stack.dtype.str, kwargs=kwargs))
            ready = read_line(stream)
            if ready.get("status") != "ready":
                raise RuntimeError(ready.get("error", "RCC worker rejected job"))
            phase("Sending full stack to RCC")
            stream.write(memoryview(stack).cast("B"))
            stream.flush()
            phase("Cellpose on RCC GPU")
            result = read_line(stream)
            if result.get("status") != "masks":
                raise RuntimeError(result.get("error", "RCC inference failed"))
            phase("Receiving stitched labels")
            return read_array(stream, list(stack.shape), "<u4")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            if getattr(self, "connection", None) is not None:
                self.connection.settimeout(600)
            req = read_line(self.rfile)
            if not hmac.compare_digest(req["token"], self.server.token):
                raise ValueError("Incorrect worker token")
            if req.get("probe") is True:
                send_line(self.wfile, {"status": "ready"})
                return
            if (req["weights"], req["version"]) != self.server.identity:
                raise ValueError("Model weights or Cellpose version differs from the microscope PC")
            send_line(self.wfile, {"status": "ready"})
            stack = read_array(self.rfile, req["shape"], req["dtype"])
            masks = self.server.model.eval(stack, **req["kwargs"])[0]
            if masks.shape != stack.shape or masks.dtype.kind not in "iu" or masks.min() < 0:
                raise ValueError("Worker returned invalid labels")
            labels = np.ascontiguousarray(masks, dtype="<u4")
            send_line(self.wfile, {"status": "masks"})
            self.wfile.write(memoryview(labels).cast("B"))
        except Exception as error:
            send_line(self.wfile, {"error": str(error)})


def report_cellpose_progress(wire):
    import logging
    import re

    class ProgressHandler(logging.Handler):
        def emit(self, record):
            match = re.search(r"(\d{1,3})%\|[^|]*\|\s*(\d+)/(\d+)", record.getMessage())
            if match:
                percent, done, total = map(int, match.groups())
                stage = "Inference batches" if record.name.endswith(".core") else "Cellpose iterations"
                send_line_prefixed(wire, b"LDPROGRESS ", dict(stage=stage, percent=percent, done=done, total=total))

    logger = logging.getLogger("cellpose")
    logger.setLevel(logging.INFO)
    logger.addHandler(ProgressHandler())


def send_line_prefixed(wire, prefix, data):
    wire.write(prefix + json.dumps(data).encode() + b"\n")
    wire.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--port", type=int, default=48731)
    args = parser.parse_args()
    if args.stdio:
        import sys
        from types import SimpleNamespace
        import base64
        wire = os.fdopen(os.dup(1), "wb", buffering=0)
        os.dup2(2, 1)
    import torch
    from cellpose import models
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        parser.error("Start this worker inside an active Slurm GPU allocation")
    identity = digest(args.weights), version("cellpose")
    model = models.CellposeModel(gpu=True, pretrained_model=str(args.weights.resolve()))
    if args.stdio:
        # Line-framed base64 keeps Slurm's stdout forwarding binary-safe.
        token = secrets.token_urlsafe(32)
        server = SimpleNamespace(identity=identity, model=model, token=token)
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        send_line_prefixed(wire, b"LDDEVICE ", dict(name=device.name, gib=round(device.total_memory / 2**30, 1),
                                                   sm=device.multi_processor_count))
        report_cellpose_progress(wire)
        wire.write(f"LDREADY {token}\n".encode())
        class Output:
            def write(self, data):
                view = memoryview(data).cast("B")
                for i in range(0, len(view), 12288):
                    wire.write(b"LD " + base64.b64encode(view[i:i+12288]) + b"\n")
            def flush(self):
                pass
        class Input:
            def readline(self, limit):
                return sys.stdin.buffer.readline(limit)
            def read(self, size):
                result = bytearray()
                while len(result) < size:
                    line = sys.stdin.buffer.readline(16386)
                    if not line:
                        raise EOFError("SSH input closed")
                    result.extend(base64.b64decode(line.strip(), validate=True))
                return bytes(result)
        while sys.stdin.buffer.readline() == b"REQUEST\n":
            Handler.handle(SimpleNamespace(server=server, rfile=Input(), wfile=Output()))
            wire.write(b"LDEND\n")
        return
    with socketserver.TCPServer(("127.0.0.1", args.port), Handler) as server:
        server.identity, server.model = identity, model
        server.token = secrets.token_urlsafe(32)
        print(f"Worker ready on {socket.gethostname()} port {args.port}. Session token: {server.token}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

