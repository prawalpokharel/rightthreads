"""Count the threads of an ONNX Runtime session, with default options and with rightthreads' options."""

import os
import tempfile

import onnxruntime

import rightthreads


def tiny_model() -> bytes:
    """A one-node ONNX model, y = Identity(x), written out by hand."""

    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            byte, n = n & 0x7F, n >> 7
            out.append(byte | 0x80 if n else byte)
            if not n:
                return bytes(out)

    def field(number: int, data: bytes) -> bytes:
        return varint(number << 3 | 2) + varint(len(data)) + data

    def integer(number: int, n: int) -> bytes:
        return varint(number << 3) + varint(n)

    tensor = field(1, integer(1, 1) + field(2, field(1, integer(1, 1))))
    node = field(1, b"x") + field(2, b"y") + field(4, b"Identity")
    graph = field(1, node) + field(2, b"g")
    graph += field(11, field(1, b"x") + field(2, tensor)) + field(12, field(1, b"y") + field(2, tensor))
    return integer(1, 7) + field(8, integer(2, 13)) + field(7, graph)


def threads() -> int:
    return len(os.listdir("/proc/self/task"))


# Under a cpuset it logs an error for each thread that it cannot pin to a CPU outside.
onnxruntime.set_default_logger_severity(4)

path = os.path.join(tempfile.mkdtemp(), "model.onnx")
with open(path, "wb") as handle:
    handle.write(tiny_model())

# The thread that creates the session also works in it, so it is counted.
start = threads()
default = onnxruntime.InferenceSession(path)
print("default options:      ", threads() - start + 1, "threads")

start = threads()
options = rightthreads.ort_session_options()
session = onnxruntime.InferenceSession(path, sess_options=options)
print("ort_session_options():", threads() - start + 1, "threads")
