"""The 65-frame streaming-encoder chunk on the GPU as one recorded CUDA graph (model written by make_gpu_encoder.py).

Any other call shape, any failure, and a failed start-up check go to the CPU copy of the shipped encoder, which gives the same outputs to float rounding."""
import threading
import warnings

import numpy as np

FRAMES = 65
_SHAPES = {"audio_signal": ((1, 128, FRAMES), np.float32), "length": ((1,), np.int64), "cache_last_channel": ((1, 24, 56, 1024), np.float32),
           "cache_last_time": ((1, 24, 1024, 8), np.float32), "cache_last_channel_len": ((1,), np.int64), "prompt_index": ((1,), np.int64)}
TOLERANCE = 0.3                                               # int8 activation rounding makes two correct encoders differ by up to ~0.2 (mean relative) on noise; a wrong graph differs by ~1


class GraphEncoder:
    def __init__(self, model, fallback, device_id=0):
        """fallback: the shipped encoder's session, or a zero-argument function returning it"""
        import onnxruntime as ort
        self._fb, self._lock, self.ok = fallback, threading.Lock(), False
        o = ort.SessionOptions(); o.log_severity_level = 3
        o.add_free_dimension_override_by_name("batch", 1); o.add_free_dimension_override_by_name("time", FRAMES)
        self.sess = ort.InferenceSession(str(model), o, providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1", "device_id": str(device_id)})])
        if self.sess.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA provider unavailable")
        rng = np.random.default_rng(0)
        feeds = {k: np.zeros(sh, dt) for k, (sh, dt) in _SHAPES.items()}
        feeds["audio_signal"] = rng.standard_normal(_SHAPES["audio_signal"][0]).astype(np.float32); feeds["length"][:] = FRAMES; feeds["prompt_index"][:] = 1
        ref = self.fallback.run(None, feeds)
        self.io = self.sess.io_binding(); self.inp = {}; self.out = []
        for k, v in feeds.items():
            self.inp[k] = ort.OrtValue.ortvalue_from_numpy(v, "cuda", device_id); self.io.bind_ortvalue_input(k, self.inp[k])
        for meta, r in zip(self.sess.get_outputs(), ref):
            self.out.append(ort.OrtValue.ortvalue_from_numpy(np.zeros(r.shape, r.dtype), "cuda", device_id)); self.io.bind_ortvalue_output(meta.name, self.out[-1])
        for _ in range(3):                                            # the first run records the graph, the others replay it
            self.sess.run_with_iobinding(self.io)
        got = self.io.copy_outputs_to_cpu()
        for a, b in zip(got, ref):
            if a.shape != b.shape or not np.all(np.isfinite(a)) or np.abs(a.astype(np.float64) - b).mean() > TOLERANCE * (np.abs(b).mean() + 1e-9):
                raise RuntimeError("graph encoder disagrees with the shipped encoder")
        self.ok = True

    @property
    def fallback(self):
        if callable(self._fb):
            self._fb = self._fb()
        return self._fb

    def _fits(self, feeds):
        return self.ok and all(k in feeds and feeds[k].shape == sh and feeds[k].dtype == dt for k, (sh, dt) in _SHAPES.items()) and int(feeds["length"][0]) == FRAMES

    def run(self, names, feeds):
        if self._fits(feeds):
            try:
                with self._lock:
                    for k in _SHAPES:
                        self.inp[k].update_inplace(np.ascontiguousarray(feeds[k]))
                    self.sess.run_with_iobinding(self.io)
                    out = self.io.copy_outputs_to_cpu()
                return out if names is None else [out[i] for i in [self._index(n) for n in names]]
            except Exception as e:
                self.ok = False
                warnings.warn(f"CUDA-graph encoder disabled after an error ({type(e).__name__}); using the CPU encoder", RuntimeWarning, stacklevel=2)
        return self.fallback.run(names, feeds)

    def _index(self, name):
        return [m.name for m in self.sess.get_outputs()].index(name)

    def get_providers(self):
        return self.sess.get_providers()
