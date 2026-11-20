build_hard_case_dataset(
    records=verified_hard_cases,
    output_dir="data/hard_cases_training",
    class_names={
        0: "car",
        1: "motorcycle",
        2: "rider",
        3: "person",
        4: "bus",
        5: "truck",
        6: "auto_rickshaw"
    },
    validation_images_dir="data/processed/idd_aw/images/val",
    min_cases=5
)