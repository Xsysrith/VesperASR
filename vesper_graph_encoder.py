"""The recognizer's encoder for a 65-frame chunk on the GPU, as one recorded CUDA graph (model written by make_gpu_encoder.py).

A probe (a shorter look at the chunk still filling) is padded to the same shape and told its true length, so it replays the same graph; only
its outputs are used, never its caches. Any other shape, any failure and a failed start-up check go to the CPU copy of the encoder, which
gives the same outputs to float rounding.
"""
import threading
import warnings

import numpy as np

# One lock for all CUDA-graph work in the process. Recording a graph is not safe beside another graph being recorded or replayed, and replays
# share buffers, so every stream of every runtime takes turns. Re-entrant: recording may run an ordinary step on the same thread.
GPU_LOCK = threading.RLock()
# grow ONNX Runtime's GPU memory by what is asked for, not by doubling, and skip the slow convolution search: about 0.7 GB less VRAM,
# same speed and outputs
CUDA_OPTIONS = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
FRAMES = 65
PROBE_OUTPUTS = (0, 1, 5, 6, 7, 8)          # encoder frames, their count and the four taps; 2..4 are the caches
TOLERANCE = 0.3                             # int8 rounding makes two correct encoders differ by up to ~0.2 (mean relative) on noise; a wrong graph by ~1
_SHAPES = {"audio_signal": ((1, 128, FRAMES), np.float32), "length": ((1,), np.int64), "cache_last_channel": ((1, 24, 56, 1024), np.float32),
           "cache_last_time": ((1, 24, 1024, 8), np.float32), "cache_last_channel_len": ((1,), np.int64), "prompt_index": ((1,), np.int64)}


def _matches(feeds, name):
    shape, dtype = _SHAPES[name]
    return name in feeds and feeds[name].shape == shape and feeds[name].dtype == dtype


class GraphEncoder:
    """has the `run`, `probe` and `get_providers` the runtime uses on an ONNX Runtime session"""

    def __init__(self, model, fallback, device_id=0):
        """fallback: the CPU encoder's session, or a function returning it (loaded when first needed)"""
        import onnxruntime as ort
        self._fallback, self.ok = fallback, False
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.add_free_dimension_override_by_name("batch", 1)
        options.add_free_dimension_override_by_name("time", FRAMES)
        with GPU_LOCK:                                              # loading and the first runs record ONNX Runtime's own graph
            provider = {"enable_cuda_graph": "1", "device_id": str(device_id), **CUDA_OPTIONS}
            self.session = ort.InferenceSession(str(model), options, providers=[("CUDAExecutionProvider", provider)])
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA provider unavailable")
            self._names = [output.name for output in self.session.get_outputs()]

            # check the graph once against the CPU encoder on noise, and bind fixed GPU buffers for every input and output
            noise = np.random.default_rng(0)
            feeds = {name: np.zeros(shape, dtype) for name, (shape, dtype) in _SHAPES.items()}
            feeds["audio_signal"] = noise.standard_normal(_SHAPES["audio_signal"][0]).astype(np.float32)
            feeds["length"][:] = FRAMES
            feeds["prompt_index"][:] = 1
            reference = self.fallback.run(None, feeds)
            self.binding = self.session.io_binding()
            self.inputs, self.outputs = {}, []
            for name, value in feeds.items():
                self.inputs[name] = ort.OrtValue.ortvalue_from_numpy(value, "cuda", device_id)
                self.binding.bind_ortvalue_input(name, self.inputs[name])
            for name, value in zip(self._names, reference):
                self.outputs.append(ort.OrtValue.ortvalue_from_numpy(np.zeros(value.shape, value.dtype), "cuda", device_id))
                self.binding.bind_ortvalue_output(name, self.outputs[-1])
            for _ in range(3):                                      # the first run records the graph, the others replay it
                self.session.run_with_iobinding(self.binding)
            for got, expected in zip(self.binding.copy_outputs_to_cpu(), reference):
                error = np.abs(got.astype(np.float64) - expected).mean() if got.shape == expected.shape else np.inf
                if not np.all(np.isfinite(got)) or error > TOLERANCE * (np.abs(expected).mean() + 1e-9):
                    raise RuntimeError("the graph encoder disagrees with the CPU encoder")
        self.ok = True

    @property
    def fallback(self):
        if callable(self._fallback):
            self._fallback = self._fallback()
        return self._fallback

    def _replay(self, feeds, keep=None):
        """the graph's outputs for feeds of its own shape, or None after turning the graph off. keep: indices of the outputs to copy back
        from the GPU (the rest are None); None copies all"""
        try:
            with GPU_LOCK:
                for name in _SHAPES:
                    self.inputs[name].update_inplace(np.ascontiguousarray(feeds[name]))
                self.session.run_with_iobinding(self.binding)
                if keep is None:
                    return self.binding.copy_outputs_to_cpu()
                return [value.numpy() if i in keep else None for i, value in enumerate(self.outputs)]
        except Exception as error:
            self.ok = False
            warnings.warn(f"the CUDA-graph encoder stopped after an error ({type(error).__name__}: {error}); using the CPU encoder", RuntimeWarning, stacklevel=3)
            return None

    def run(self, names, feeds):
        fits = self.ok and all(_matches(feeds, name) for name in _SHAPES) and int(feeds["length"][0]) == FRAMES
        out = self._replay(feeds) if fits else None
        if out is None:
            return self.fallback.run(names, feeds)
        return out if names is None else [out[self._names.index(name)] for name in names]

    def probe(self, feeds):
        """as `run(None, feeds)` for a shorter look at the filling chunk. Only the first out[1] encoder frames mean anything. The caches are
        not copied back from the graph (they are None): a probe never commits them"""
        audio = feeds["audio_signal"]
        short = audio.ndim == 3 and audio.shape[:2] == (1, 128) and audio.shape[2] < FRAMES and int(feeds["length"][0]) == audio.shape[2]
        if self.ok and short and audio.dtype == np.float32 and all(_matches(feeds, name) for name in _SHAPES if name != "audio_signal"):
            padded = np.concatenate([audio, np.repeat(audio[:, :, -1:], FRAMES - audio.shape[2], 2)], 2)
            out = self._replay(dict(feeds, audio_signal=padded), PROBE_OUTPUTS)
            if out is not None:
                return out
        return self.run(None, feeds)

    def get_providers(self):
        return self.session.get_providers()
