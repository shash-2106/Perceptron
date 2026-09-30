from ultralytics import YOLO

def main():
    model = YOLO("yolov8m.pt")
    model.train(
        data="configs/domain1_pcb.yaml",
        epochs=15,
        imgsz=640,
        batch=16,
        project="experiments/domain1_pcb",
        name="baseline_run"
    )

if __name__ == "__main__":
    main()
