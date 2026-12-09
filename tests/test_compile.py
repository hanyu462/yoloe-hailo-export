"""File naming of the compile stage (the compiler itself needs the Hailo DFC)."""

from hailo.compile import hef_name


def test_hef_name_drops_the_quantized_suffix():
    assert hef_name("har/yoloe-v8s-quantized.har") == "yoloe-v8s.hef"
    assert hef_name("har/yoloe-v8s-det-quantized.har") == "yoloe-v8s-det.hef"
    assert hef_name("other.har") == "other.hef"
