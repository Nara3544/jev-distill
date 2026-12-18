"""Single-owner inference wrapper. Text bypasses every LoRA projection."""
from threading import Lock


class ImageRoute:
    def __init__(self, student):
        from .h2o_student import _get, _set
        from mlx_vlm.trainer.peft import LoRALinear
        self._set = _set
        self._lock = Lock()
        self._student = student
        self._slots = []
        cfg = student.lora_config
        for i in cfg["layers"]:
            block = student.lm.model.layers[i]
            for key in cfg["keys"]:
                layer = _get(block, key)
                if isinstance(layer, LoRALinear):
                    self._slots.append((block, key, layer))
        if not self._slots or len(self._slots) != cfg["n_modules"]:
            raise ValueError("Unexpected LoRA module count")
        self._enabled = True

    def prepare(self, row):
        with self._lock:
            return self._student.prepare(row)

    def predict(self, prep, use_vision_cache=False):
        with self._lock:
            if self._student.model.training:
                raise RuntimeError("ImageRoute is for inference only")
            enabled = prep["pixel_values"] is not None
            if self._enabled != enabled:
                self._enabled = None
                for block, key, layer in self._slots:
                    self._set(block, key, layer if enabled else layer.linear)
                self._enabled = enabled
            return self._student.predict(prep, use_vision_cache=use_vision_cache)
