# train_yolo_wandb.py
import os
from ultralytics import YOLO
import wandb

# -----------------------------
# Set W&B environment variables
# -----------------------------
# os.environ["WANDB_API_KEY"] = "306a1b80335aa054bde6d268270d76dcaccef291"
os.environ["WANDB_PROJECT"] = "rgb_people_detection"
os.environ["WANDB_ENTITY"] = "team-chiron"
# os.environ["WANDB_MODE"] = "online"  # force online logging

# Initialize a W&B run
wandb.init(project=os.environ["WANDB_PROJECT"], entity=os.environ["WANDB_ENTITY"])

# -----------------------------
# Define YOLO model & dataset
# -----------------------------
model_path = "/ocean/projects/cis220039p/marveldo/ultralytics/yolo11l.pt"
data_path = "/ocean/projects/cis220039p/marveldo/datasets/ugv_combined/ugv_combined.yaml"

# Load the YOLO model
model = YOLO(model_path)

# -----------------------------
# Train the model
# -----------------------------
model.train(
    data=data_path,
    epochs=100,
    imgsz=640,
    batch=24,
    device=0,
    project="/ocean/projects/cis220039p/marveldo/ultralytics/runs",
    name="ugv_combined_yolov11_run1",
    tracker="wandb"  # this ensures metrics sync to W&B
)

# Finish the W&B run
wandb.finish()
