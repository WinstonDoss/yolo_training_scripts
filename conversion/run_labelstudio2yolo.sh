#!/bin/bash
python DataUtils.py labelstudio2coco \
   --format yolo \
   --annotation_id 79604961 \
   --output_dir output/yolo \
   --visualize_results \
   --num_samples 10    # Number of visualized samples to generate (sanity check)
   # --reencode