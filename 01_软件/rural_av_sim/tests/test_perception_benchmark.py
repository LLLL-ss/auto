import numpy as np
import pytest

from tools.benchmark_perception import compare, read_images


def test_comparison_class_sensitive_matching_and_mask_overlap():
    ref = dict(inputs=np.array(["A"]), road=np.array([[[.8, .1], [.7, .8]]]),
               depth=np.array([[[1., np.nan], [2., 3.]]]),
               detection_0=np.array([[0., 0., 10., 10., .8, 1.], [10., 10., 20., 20., .7, 2.]]))
    trial = dict(ref, road=np.array([[[.8, .9], [.7, .8]]]),
                 depth=np.array([[[1., 9.], [3., 4.]]]),
                 detection_0=np.array([[10., 10., 20., 20., .7, 3.], [0., 0., 10., 10., .6, 1.]]))
    result = compare(ref, trial)
    assert result["road_mask_iou"] == .75
    assert result["depth_mae_m"] == pytest.approx(2/3)
    assert result["depth_common_pixels"] == 3
    assert result["matched_boxes"] == 1 and result["extra_boxes"] == result["missing_boxes"] == 1
    assert result["mean_score_delta"] == pytest.approx(.2)


def test_comparison_rejects_unpaired_inputs_or_missing_detection():
    ref = {"inputs": np.array(["A"]), "road": np.ones((1, 2, 2)), "detection_0": np.empty((0, 6))}
    with pytest.raises(ValueError):
        compare(ref, dict(ref, inputs=np.array(["B"])))
    with pytest.raises(ValueError):
        compare(ref, {k: v for k, v in ref.items() if not k.startswith("detection")})


def test_reject_bad_image_before_loading_models(tmp_path):
    path = tmp_path/"bad.jpg"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        read_images([path])


def test_mixed_precision_trial_is_cuda_only_and_keeps_reference_shapes():
    from ruralav.config import load_config
    from tools.benchmark_perception import benchmark_options
    cfg = load_config("configs/cloud_ascend.yaml")
    for device in ("cpu", "npu:0"):
        with pytest.raises(ValueError, match="CUDA"):
            benchmark_options(cfg, device, True)
    benchmark_options(cfg, "cuda", True)
    seg = cfg["segmentation"]["segformer"]
    depth = cfg["obstacles"]["distance"]["metric_depth"]
    assert seg["fp16"] and depth["half"] and depth["attention"] == "sdpa"
    assert cfg["obstacles"]["fp16"] and cfg["obstacles"]["hazards"]["fp16"]
    benchmark_options(cfg, "cpu", False)
    assert not seg["fp16"] and not depth["half"] and depth["attention"] == "eager"
    assert seg["input_size"] == seg["cpu_input_size"]
