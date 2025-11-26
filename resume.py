from ultralytics import YOLO

checkpoint = "/ocean/projects/cis220039p/marveldo/ultralytics/runs/ugv_combined_yolov11_run1/weights/last.pt"

model = YOLO(checkpoint)

model.train(
    resume=True,
    device=0
)
