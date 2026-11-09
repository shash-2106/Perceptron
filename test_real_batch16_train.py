import time
import psutil
from ultralytics import YOLO

print("=== Batch 16 IDD-AW Real Training Step Test ===")
vm_init = psutil.virtual_memory()
print(f"System RAM: Total {vm_init.total / (1024**3):.1f} GB | Available {vm_init.available / (1024**3):.1f} GB")

model = YOLO("yolov8m.pt")

t0 = time.time()
# Run 1 epoch, batch 16 on IDD-AW
results = model.train(
    data="configs/domain2_idd.yaml",
    epochs=1,
    imgsz=640,
    batch=16,
    device="mps",
    project="experiments/domain2_driving/benchmarks",
    name="batch16_epoch1",
    exist_ok=True,
    seed=0,
    deterministic=True,
    save=False,
    val=False, # train throughput only first
    plots=False,
    workers=2
)
t_epoch = time.time() - t0
print(f"\n[✓] Completed 1 epoch in {t_epoch:.2f}s ({t_epoch/60:.2f} min)")

vm_end = psutil.virtual_memory()
print(f"RAM at End: Available {vm_end.available / (1024**3):.1f} GB")
