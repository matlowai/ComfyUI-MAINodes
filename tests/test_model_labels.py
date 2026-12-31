"""CPU-only workflow label tests. No model reads, signing or credential access."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mai_provenance as p


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def graph():
    return {
        "base": node("UNETLoader", unet_name="local/Base"),
        "clip": node("CLIPLoader", clip_name="not-an-adapter"),
        "first": node("LoraLoaderModelOnly", model=["base", 0], lora_name=r"hidden\Pika", strength_model=1),
        "second": node("LoraLoaderModelOnly", model=["first", 0], lora_name="Clock", strength_model=-1),
        "out": node("SaveVideo", video=["second", 0]),
    }


class LabelTests(unittest.TestCase):
    def test_order_repetition_and_fanout(self):
        g = graph()
        g["out"]["inputs"]["other"] = ["second", 0]
        self.assertEqual(p.system_name(g, "out"), "Base + Pika + Clock")
        g["second"]["inputs"]["lora_name"] = "Pika"
        self.assertEqual(p.system_name(g, "out"), "Base + Pika + Pika")
        g["first"]["inputs"]["strength_model"] = 0
        self.assertEqual(p.system_name(g, "out"), "Base + Pika")
        g["second"]["inputs"]["enabled"] = False
        self.assertEqual(p.system_name(g, "out"), "Base")

    def test_dynamic_malformed_unknown(self):
        g = graph()
        for value in (None, False, "1", float("nan"), float("inf"), ["scale", 0]):
            g["second"]["inputs"]["strength_model"] = value
            self.assertEqual(p.system_name(g, "out"), "unknown")
        g["second"] = node("UnsupportedLoRA", model=["first", 0])
        self.assertEqual(p.system_name(g, "out"), "unknown")
        g["second"] = node("Cycle", input=["out", 0])
        self.assertEqual(p.system_name(g, "out"), "unknown")
        self.assertEqual(p.system_name(g, "out", "Public v1"), "Public v1")
        self.assertEqual(p.system_name(g, "out", "/private/file"), "unknown")

    def test_compare_and_branch_selection(self):
        g = graph()
        g["out"] = node("MAIVideoCompare", video_1=["second", 0], video_2=["first", 0])
        original = copy.deepcopy(g)
        self.assertEqual(p.system_name(g, "out"), "unknown")
        self.assertEqual(p.system_name(p.upstream(g,"out","video_1"), "out"), "Base + Pika + Clock")
        self.assertEqual(p.system_name(p.upstream(g,"out","video_2"), "out"), "Base + Pika")
        self.assertEqual(g, original)
        g["out"] = node("SaveVideo", video=["branch", 0])
        g["branch"] = node("BranchNode", branch="A", branch_names=["A","B"],
                           **{"autogrow.branch0":["first",0], "autogrow.branch1":["second",0]})
        self.assertEqual(p.system_name(g, "out"), "Base + Pika")
        g["branch"]["inputs"]["branch"] = ["selector", 0]
        self.assertEqual(p.system_name(g, "out"), "unknown")

    def test_incompatible_histories(self):
        g = graph()
        g["out"]["inputs"]["audio"] = ["first", 0]
        self.assertEqual(p.system_name(g, "out"), "unknown")
        g["other"] = node("UNETLoader", unet_name="local/Base")
        g["out"]["inputs"]["audio"] = ["other", 0]
        self.assertEqual(p.system_name(g, "out"), "unknown")

    def test_clip_strength_on_consumed_port_only(self):
        g = graph()
        g["second"] = node("LoraLoader", model=["first",0], clip=["clip",0],
                           lora_name="ClipOnly", strength_model=0, strength_clip=1)
        self.assertEqual(p.system_name(g, "out"), "Base + Pika")
        g["out"]["inputs"]["text"] = ["second",1]
        self.assertEqual(p.system_name(g, "out"), "Base + Pika + ClipOnly")
        g["second"]["inputs"]["strength_clip"] = ["first",0]
        self.assertEqual(p.system_name(g, "out"), "unknown")

    def test_rgthree_power(self):
        g = graph()
        g["second"] = node("Power Lora Loader (rgthree)", model=["first",0], clip=["clip",0],
                           lora_9=dict(on=True, lora="B", strength=-1, strengthTwo=0),
                           lora_2=dict(on=True, lora="A", strength=0, strengthTwo=1),
                           lora_3=dict(on=False, lora="Off", strength=1),
                           lora_4=dict(on=True, lora="B", strength=1, strengthTwo=None))
        self.assertEqual(p.system_name(g, "out"),"Base + Pika + B + B")
        g["out"]["inputs"]["text"] = ["second",1]
        self.assertEqual(p.system_name(g, "out"),"Base + Pika + B + A + B")
        g["second"]["inputs"]["lora_2"]["on"] = ["gate",0]
        self.assertEqual(p.system_name(g, "out"), "unknown")

    def test_numbered_stacks(self):
        g = graph()
        g["second"] = node("Lora Loader Stack (rgthree)", model=["first",0], clip=["clip",0],
                           lora_04="D", strength_04=-1, lora_01="A", strength_01=1,
                           lora_02="None", strength_02=1, lora_03="C", strength_03=0)
        self.assertEqual(p.system_name(g, "out"), "Base + Pika + A + D")
        g["second"] = node("H3LoraStack",model=["first",0],lora_1="A",strength_1=1)
        self.assertEqual(p.system_name(g, "out"), "Base + Pika + A")


if __name__ == "__main__":
    unittest.main(verbosity=2)
