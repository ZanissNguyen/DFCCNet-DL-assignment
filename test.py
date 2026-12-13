
# Resnet50FPN được import để pickle của backbone.pth unpickle được
from model import DensityRegressor, Resnet50FPN
from utils import MAPS, Transform, extract_features, visualize, set_conv_dir, load_checkpoint
from PIL import Image

import os
import torch
import json
import numpy as np
import time

from tqdm import tqdm
from os.path import join

from config import load_config
from regressor_factory import build_regressor


# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------

cfg = load_config("test")
set_conv_dir(cfg.conv_dir)

data_path = cfg.data_path
anno_file = join(data_path, cfg.anno_file)
data_split_file = join(data_path, cfg.split_file)
im_dir = join(data_path, cfg.images_dir)

output_dir = cfg.output_dir
vis_dir = join(output_dir, "visualizations")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(vis_dir, exist_ok=True)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 2. LOAD MODEL
# ---------------------------------------------------------------------------

resnet50_conv = load_checkpoint(cfg.backbone_ckpt)
resnet50_conv.to(device)
resnet50_conv.eval()

regressor = build_regressor(cfg)
regressor.load_state_dict(load_checkpoint(cfg.regressor_ckpt))
regressor.to(device)
regressor.eval()

print("[model] Backbone:", cfg.backbone_ckpt)
print("[model] Regressor:", cfg.regressor_ckpt)
print("[device]", device)


# ---------------------------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------------------------

with open(anno_file) as f:
    annotations = json.load(f)

with open(data_split_file) as f:
    data_split = json.load(f)

im_ids = data_split[cfg.eval_split]

if len(im_ids) == 0:
    raise ValueError("Evaluation split is empty: {}".format(cfg.eval_split))


# ---------------------------------------------------------------------------
# 4. HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def prepare_image(im_id):
    image = Image.open(join(im_dir, im_id))
    image.load()

    sample = {"image": image}
    sample = Transform(sample)

    return sample["image"].unsqueeze(0).to(device)


def predict(image):
    features = extract_features(resnet50_conv, image, MAPS)
    output = regressor(features)
    return output


# ---------------------------------------------------------------------------
# 5. GPU WARM-UP
# ---------------------------------------------------------------------------

print("Warming up GPU...")

warmup_image = prepare_image(im_ids[0])

with torch.inference_mode():
    for _ in range(10):
        _ = predict(warmup_image)

if device.type == "cuda":
    torch.cuda.synchronize()

del warmup_image

print("Warm-up completed.")


# ---------------------------------------------------------------------------
# 6. EVALUATION
# ---------------------------------------------------------------------------

cnt = 0
SAE = 0.0
SSE = 0.0

inference_times = []
end_to_end_times = []

predictions = []

print("\nEvaluation on {} data".format(cfg.eval_split))

pbar = tqdm(im_ids)

for im_id in pbar:

    # End-to-end timer: đọc ảnh -> preprocessing -> inference
    if device.type == "cuda":
        torch.cuda.synchronize()

    t_start = time.perf_counter()

    anno = annotations[im_id]
    dots = np.array(anno["points"])

    image = prepare_image(im_id)

    # -------------------------------------------------------
    # Model inference timer: backbone + decoder
    # -------------------------------------------------------

    if device.type == "cuda":
        torch.cuda.synchronize()

    t_infer_start = time.perf_counter()

    with torch.inference_mode():
        output = predict(image)

    if device.type == "cuda":
        torch.cuda.synchronize()

    t_infer_end = time.perf_counter()

    inference_time = t_infer_end - t_infer_start

    # -------------------------------------------------------
    # Metrics
    # -------------------------------------------------------

    gt_cnt = int(dots.shape[0])
    pred_cnt = float(output.sum().item())

    err = abs(gt_cnt - pred_cnt)

    cnt += 1
    SAE += err
    SSE += err ** 2

    inference_times.append(inference_time)

    # End-to-end time
    t_end = time.perf_counter()
    end_to_end_time = t_end - t_start

    end_to_end_times.append(end_to_end_time)

    # -------------------------------------------------------
    # Per-image predictions
    # -------------------------------------------------------

    predictions.append({
        "image_id": im_id,
        "gt_count": gt_cnt,
        "pred_count": pred_cnt,
        "absolute_error": float(err),
        "inference_time": float(inference_time),
        "end_to_end_time": float(end_to_end_time)
    })

    # -------------------------------------------------------
    # Progress
    # -------------------------------------------------------

    current_mae = SAE / cnt
    current_rmse = (SSE / cnt) ** 0.5

    pbar.set_description(
        "{:<8}: actual-predicted: {:6d}, {:6.1f}, "
        "error: {:6.1f}. Current MAE: {:5.2f}, RMSE: {:5.2f}".format(
            im_id,
            gt_cnt,
            pred_cnt,
            err,
            current_mae,
            current_rmse
        )
    )

    # -------------------------------------------------------
    # Visualization
    # -------------------------------------------------------

    rslt_file = join(
        vis_dir,
        "{}_myout.png".format(os.path.splitext(im_id)[0])
    )

    visualize(
        image.squeeze(0).detach().cpu(),
        output.detach().cpu(),
        rslt_file,
        dots
    )


# ---------------------------------------------------------------------------
# 7. AGGREGATE METRICS
# ---------------------------------------------------------------------------

avg_inference_time = float(np.mean(inference_times))
avg_end_to_end_time = float(np.mean(end_to_end_times))

inference_fps = (
    1.0 / avg_inference_time
    if avg_inference_time > 0 else 0.0
)

end_to_end_fps = (
    1.0 / avg_end_to_end_time
    if avg_end_to_end_time > 0 else 0.0
)

mae = SAE / cnt
rmse = (SSE / cnt) ** 0.5


# ---------------------------------------------------------------------------
# 8. SAVE METRICS
# ---------------------------------------------------------------------------

metrics = {
    "eval_split": cfg.eval_split,
    "num_images": cnt,

    "mae": float(mae),
    "rmse": float(rmse),

    "average_inference_time": avg_inference_time,
    "inference_fps": inference_fps,

    "average_end_to_end_time": avg_end_to_end_time,
    "end_to_end_fps": end_to_end_fps
}

metrics_file = join(output_dir, "metrics.json")

with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=4)


# ---------------------------------------------------------------------------
# 9. SAVE PER-IMAGE PREDICTIONS
# ---------------------------------------------------------------------------

predictions_file = join(output_dir, "predictions.json")

with open(predictions_file, "w") as f:
    json.dump(predictions, f, indent=4)


# ---------------------------------------------------------------------------
# 10. FINAL REPORT
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

print("Split:                  {}".format(cfg.eval_split))
print("Number of images:       {}".format(cnt))
print("-" * 60)

print("MAE:                    {:.4f}".format(mae))
print("RMSE:                   {:.4f}".format(rmse))

print("-" * 60)

print("Average inference time: {:.6f} s".format(avg_inference_time))
print("Inference FPS:          {:.2f}".format(inference_fps))

print("-" * 60)

print("Average end-to-end:     {:.6f} s".format(avg_end_to_end_time))
print("End-to-end FPS:         {:.2f}".format(end_to_end_fps))

print("=" * 60)

print("\nArtifacts saved:")
print("- Metrics:     {}".format(metrics_file))
print("- Predictions: {}".format(predictions_file))
print("- Visualizations: {}".format(vis_dir))
