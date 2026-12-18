import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
from jevdistill.image_route import ImageRoute


class ImageRouteTest(unittest.TestCase):
    def setUp(self):
        class Adapter:
            linear = object()

        self.layer = Adapter()
        self.block = NS(proj=self.layer)
        self.student = NS(model=NS(training=False), lm=NS(model=NS(layers=[self.block])),
                          lora_config=dict(layers=[0], keys=["proj"], n_modules=1),
                          predict=lambda prep, use_vision_cache: self.block.proj)
        patcher = patch.dict(sys.modules, {
            "jevdistill.h2o_student": NS(_get=getattr, _set=setattr),
            "mlx_vlm.trainer.peft": NS(LoRALinear=Adapter)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.route = ImageRoute(self.student)

    def test_alternate(self):
        for present in (False, True, True, False, False, True):
            got = self.route.predict({"pixel_values": 0 if present else None})
            self.assertIs(got, self.layer if present else self.layer.linear)

    def test_training_or_incomplete_adapter(self):
        self.student.model.training = True
        with self.assertRaises(RuntimeError):
            self.route.predict({"pixel_values": None})
        self.student.lora_config["n_modules"] = 2
        with self.assertRaises(ValueError):
            ImageRoute(self.student)
