"""Exercise the RCC transport without a GPU, SSH credentials, or hardware."""
import socketserver
import threading
from importlib.metadata import version

import numpy as np
import pytest
from napari_raman_widget.rcc_cellpose import Handler, digest, remote_masks


def test_gpu_worker_transfer_and_preflight(tmp_path):
    weights = tmp_path / "test-weights"
    weights.write_bytes(b"example")
    stack = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)

    class Model:
        def eval(self, image, **kwargs):
            np.testing.assert_array_equal(image, stack)
            assert kwargs == {"z_axis": 0}
            return image.astype(np.uint32), None

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as server:
        server.model = Model()
        server.token = "session"
        server.identity = digest(weights), version("cellpose")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def run(token):
            return remote_masks(stack, weights, {"z_axis": 0}, server.server_address[1], token, lambda _: None)
        try:
            np.testing.assert_array_equal(run("session"), stack)
            with pytest.raises(RuntimeError, match="token"):
                run("wrong")
            weights.write_bytes(b"different")
            with pytest.raises(RuntimeError, match="weights"):
                run("session")
        finally:
            server.shutdown()
            thread.join()

