# Combines multiple YOLO-format datasets and splits them directly
# into train/val/test sets.
#
# Automatically detects both flat and nested YOLO structures:
#  - Flat:    images and labels in the same folder
#  - Nested:  images/ and labels/ subfolders
#
# Adds progress bars for file copying using tqdm
# and handles duplicate filenames safely.

import os
import shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import re

# --- Configuration ---
SOURCE_DIRS = [
    '/ocean/projects/cis220039p/marveldo/data_scripts/output/yolo/52006845',
    '/ocean/projects/cis220039p/marveldo/data_scripts/output/yolo/52026450',
    '/ocean/projects/cis220039p/marveldo/data_scripts/output/yolo/52026483',
    '/ocean/projects/cis220039p/marveldo/data_scripts/output/yolo/79604961',


]

OUTPUT_DIR = '/ocean/projects/cis220039p/marveldo/datasets'


# Option: skip empty label files
SKIP_EMPTY_LABELS = True

# Split ratios (must sum to 1.0)
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# --- Validation ---
if not abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-6:
    raise ValueError("Split ratios must sum to 1.0.")


def find_yolo_paths(source_dir):
    """
    Detects YOLO dataset structure inside `source_dir`.
    Returns the paths to image and label directories.
    """
    images_dir, labels_dir = None, None

    # Case 1: nested structure
    nested_images = os.path.join(source_dir, "images")
    nested_labels = os.path.join(source_dir, "labels")
    if os.path.isdir(nested_images) and os.path.isdir(nested_labels):
        images_dir, labels_dir = nested_images, nested_labels
    else:
        # Case 2: flat structure (both images and labels in same folder)
        images_dir = labels_dir = source_dir

    return images_dir, labels_dir


def extract_frame_index(name):
    # Extract numbers from filename, e.g., "frame_00123" → 123
    nums = re.findall(r'\d+', name)
    return int(nums[-1]) if nums else 0

def sequential_split(pairs):
    # Sort pairs by extracted frame index
    sorted_pairs = sorted(pairs, key=lambda x: extract_frame_index(x[0]))

    total = len(sorted_pairs)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_pairs = sorted_pairs[:train_end]
    val_pairs   = sorted_pairs[train_end:val_end]
    test_pairs  = sorted_pairs[val_end:]

    return train_pairs, val_pairs, test_pairs

def collect_file_pairs(source_dirs):
    """
    Scans multiple source directories (each can be nested or flat) and collects valid (image, label) pairs.
    Returns a list of tuples: (unique_name, img_path, label_path).
    """
    image_extensions = ('.png', '.jpg', '.jpeg')
    pairs = []

    for idx, source_dir in enumerate(source_dirs):
        if not os.path.isdir(source_dir):
            print(f"⚠️ Skipping missing directory: {source_dir}")
            continue

        print(f"\n📁 Scanning {source_dir}")
        images_dir, labels_dir = find_yolo_paths(source_dir)

        # Collect images
        image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(image_extensions)]
        base_names = [os.path.splitext(f)[0] for f in image_files]

        folder_tag = os.path.basename(os.path.normpath(source_dir))
        valid_pairs = 0

        for name in base_names:
            img_path = None
            for ext in image_extensions:
                path = os.path.join(images_dir, f"{name}{ext}")
                if os.path.exists(path):
                    img_path = path
                    break
            if not img_path:
                continue

            label_path = os.path.join(labels_dir, f"{name}.txt")
            if not os.path.exists(label_path):
                continue

            if SKIP_EMPTY_LABELS and os.path.getsize(label_path) == 0:
                continue

            unique_name = f"{folder_tag}_{idx}_{name}"
            pairs.append((unique_name, img_path, label_path))
            valid_pairs += 1

        print(f"→ Found {valid_pairs} valid pairs in {source_dir}")

    if not pairs:
        raise RuntimeError("No valid image/label pairs found in any source directory.")

    print(f"\n✅ Total valid pairs collected: {len(pairs)}")
    return pairs


def create_split_directories(output_dir):
    """Creates the output directory structure for YOLO format."""
    for dtype in ['images', 'labels']:
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(output_dir, dtype, split), exist_ok=True)


def copy_split_files(pairs, split_name, output_dir):
    """Copies files for a given split directly to the output directory with a progress bar."""
    img_target = os.path.join(output_dir, 'images', split_name)
    lbl_target = os.path.join(output_dir, 'labels', split_name)

    print(f"\n📦 Copying {len(pairs)} items to '{split_name}' split...")

    for unique_name, img_path, label_path in tqdm(pairs, desc=f"Copying {split_name}", unit="file"):
        img_ext = os.path.splitext(img_path)[1]
        shutil.copy2(img_path, os.path.join(img_target, f"{unique_name}{img_ext}"))
        shutil.copy2(label_path, os.path.join(lbl_target, f"{unique_name}.txt"))

    print(f"✅ Finished copying to '{split_name}'.")


if __name__ == '__main__':
    # 1. Gather all valid pairs
    # 1. Gather all valid pairs
    pairs = collect_file_pairs(SOURCE_DIRS)

    # 1.5 Downsample: keep every Nth frame
    DOWNSAMPLE_EVERY = 50
    # Sort once before downsampling
    pairs = sorted(pairs, key=lambda x: extract_frame_index(x[0]))

    # Downsample every Nth frame
    pairs = pairs[::DOWNSAMPLE_EVERY]


    print(f"📉 Downsampled to {len(pairs)} pairs (keeping every {DOWNSAMPLE_EVERY}th frame)")


    # 2. Create output split directories
    create_split_directories(OUTPUT_DIR)

    # 3. Split data
    train_pairs, val_pairs, test_pairs = sequential_split(pairs)

    # val_pairs, test_pairs = train_test_split(
    #     val_test_pairs, test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)), random_state=42, shuffle=True
    # )

    print("\n--- Split Summary ---")
    print(f"Train: {len(train_pairs)}")
    print(f"Val:   {len(val_pairs)}")
    print(f"Test:  {len(test_pairs)}")

    # 4. Copy directly to split folders with progress bars
    copy_split_files(train_pairs, 'train', OUTPUT_DIR)
    copy_split_files(val_pairs, 'val', OUTPUT_DIR)
    copy_split_files(test_pairs, 'test', OUTPUT_DIR)

    print("\n🎯 Dataset combination and split complete!")
    print(f"Final YOLO dataset available in: {OUTPUT_DIR}")