import os
import shutil
import random
from pathlib import Path

def convert_to_yolo():
    data_raw_dir = Path("data/raw/pcb/DeepPCB")
    output_dir = Path("data/processed/pcb")
    
    # Create output directories
    for split in ["train", "val"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    
    # Gather all images and labels
    all_samples = []
    
    # DeepPCB has train, valid, test splits, we'll combine and re-split
    for split_dir in ["train", "valid", "test"]:
        img_dir = data_raw_dir / split_dir / "images"
        lbl_dir = data_raw_dir / split_dir / "labels"
        
        if not img_dir.exists() or not lbl_dir.exists():
            continue
            
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if lbl_path.exists():
                all_samples.append((img_path, lbl_path))
                
    # Shuffle and split 80/20
    random.seed(42)
    random.shuffle(all_samples)
    
    split_idx = int(len(all_samples) * 0.8)
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]
    
    img_width, img_height = 640, 640
    
    def process_samples(samples, split_name):
        for img_path, lbl_path in samples:
            # Create symlink for image
            out_img = output_dir / "images" / split_name / img_path.name
            if not out_img.exists():
                os.symlink(img_path.absolute(), out_img.absolute())
                
            # Process label
            out_lbl = output_dir / "labels" / split_name / lbl_path.name
            with open(lbl_path, "r") as f:
                lines = f.readlines()
                
            yolo_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                # xmin, ymin, xmax, ymax, class_id
                xmin, ymin, xmax, ymax, class_id = map(float, parts[:5])
                
                # Make 0-indexed (DeepPCB uses 1-6)
                class_id = int(class_id) - 1
                
                # Convert to YOLO (center_x, center_y, width, height) normalized
                w = (xmax - xmin) / img_width
                h = (ymax - ymin) / img_height
                cx = (xmin + xmax) / 2.0 / img_width
                cy = (ymin + ymax) / 2.0 / img_height
                
                yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                
            with open(out_lbl, "w") as f:
                f.writelines(yolo_lines)
                
    print(f"Processing {len(train_samples)} training samples...")
    process_samples(train_samples, "train")
    
    print(f"Processing {len(val_samples)} validation samples...")
    process_samples(val_samples, "val")
    
    print("Done standardizing to YOLO format.")

if __name__ == "__main__":
    convert_to_yolo()
