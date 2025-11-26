# test_yolo_wandb.py
import os
from ultralytics import YOLO
import wandb

# -----------------------------
# Set W&B environment variables
# -----------------------------
os.environ["WANDB_PROJECT"] = "rgb_people_detection"
os.environ["WANDB_ENTITY"] = "team-chiron"

# Start W&B run
wandb.init(project=os.environ["WANDB_PROJECT"], entity=os.environ["WANDB_ENTITY"])

# -----------------------------
# Model and dataset paths
# -----------------------------
best_model_path = "/ocean/projects/cis220039p/marveldo/ultralytics/runs/ugv_combined_yolov11_run1/weights/best.pt"
data_path = "/ocean/projects/cis220039p/marveldo/datasets/ugv_combined/ugv_combined.yaml"

# Load trained model
model = YOLO(best_model_path)

# -----------------------------
# Run evaluation on TEST set
# -----------------------------
results = model.val(
    data=data_path,
    split="test",    # <<< IMPORTANT: tells YOLO to use test: section of YAML
    imgsz=640,
    batch=24,
    device=0,
    project="/ocean/projects/cis220039p/marveldo/ultralytics/runs",
    name="ugv_combined_yolov11_test_eval",
    tracker="wandb"
)

# Finish W&B run
wandb.finish()

print("\n🎯 Test evaluation complete!")
print("Results saved to:")
print(results.save_dir)
