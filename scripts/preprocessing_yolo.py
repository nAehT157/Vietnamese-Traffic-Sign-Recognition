
import argparse
import cv2
import yaml
import random
import shutil
import textwrap
import numpy as np
import matplotlib.pyplot as plt

import albumentations as A

from pathlib import Path
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Project root: one level above src/
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "maitam"
    / "vietnamese-traffic-signs"
    / "versions"
    / "8"
    / "archive"
)

IMAGE_DIR = DATASET_DIR / "images"
LABEL_DIR = DATASET_DIR / "labels"

SPLIT_DIR = DATASET_DIR / "split_dataset"

TRAIN_LIST = SPLIT_DIR / "train_files.txt"
TEST_LIST = SPLIT_DIR / "test_files.txt"

CLASS_FILE = DATASET_DIR / "classes.txt"
CLASS_EN_FILE = DATASET_DIR / "classes_en.txt"
CLASS_VIE_FILE = DATASET_DIR / "classes_vie.txt"

OUTPUT_DIR = PROJECT_DIR / "preprocessing_output"

# Image configuration (800 preserves small distant signs better than 640)
IMG_SIZE = 800

# Dataset configuration
VAL_RATIO = 0.15
# Default 0 offline copies so Ultralytics handles traffic-sign-safe online augmentation cleanly
AUGMENT_COPIES = 0

# Language: "en" or "vie"
LANGUAGE = "vie"

# Random seed
RANDOM_SEED = 42

# Image extensions
EXTENSIONS = [".jpg", ".jpeg", ".png"]

# Visualization configuration
PANEL_WIDTH = 360

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 2. CREATE OUTPUT DIRECTORIES
# ============================================================

def create_directories():

    for split in ["train", "val", "test"]:

        (OUTPUT_DIR / "processed" / "images" / split).mkdir(
            parents=True, exist_ok=True
        )

        (OUTPUT_DIR / "processed" / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

        (OUTPUT_DIR / "classification" / split).mkdir(
            parents=True, exist_ok=True
        )

    (OUTPUT_DIR / "augmented" / "images" / "train").mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "augmented" / "labels" / "train").mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT_DIR / "visualization").mkdir(
        parents=True, exist_ok=True
    )

    print("[INFO] Output directories created.")


# ============================================================
# 3. CHECK DATASET
# ============================================================

def check_dataset():

    required_paths = [
        IMAGE_DIR,
        LABEL_DIR,
        TRAIN_LIST,
        TEST_LIST,
        CLASS_FILE,
        CLASS_EN_FILE,
        CLASS_VIE_FILE
    ]

    for path in required_paths:

        if not path.exists():

            raise FileNotFoundError(
                f"Required dataset path not found:\n{path}"
            )

    print("[INFO] Dataset structure verified.")


# ============================================================
# 4. LOAD CLASS NAMES
# ============================================================

def load_class_names(language="vie"):

    if language == "en":

        class_path = CLASS_EN_FILE

    elif language == "vie":

        class_path = CLASS_VIE_FILE

    else:

        raise ValueError(
            "LANGUAGE must be 'en' or 'vie'."
        )

    def read_class_file(path):

        with open(
            path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            names = [
                line.strip()
                for line in f.readlines()
            ]

        return names

    names = read_class_file(class_path)

    # Also verify the other language file
    english_names = read_class_file(CLASS_EN_FILE)
    vietnamese_names = read_class_file(CLASS_VIE_FILE)

    if len(english_names) != len(vietnamese_names):

        raise ValueError(
            "classes_en.txt and classes_vie.txt "
            "have different numbers of classes."
        )

    if not names or any(not name for name in names):

        raise ValueError(
            f"Invalid or empty class names in {class_path}"
        )

    print("\n========== CLASS INFORMATION ==========")

    print("Language:", language)
    print("Number of classes:", len(names))

    for class_id, name in enumerate(names):

        print(f"Class ID {class_id}: {name}")

    return names


# ============================================================
# 5. READ IMAGE FILE LIST
# ============================================================

def read_file_list(list_path):

    if not list_path.exists():

        raise FileNotFoundError(list_path)

    files = []

    with open(
        list_path,
        "r",
        encoding="utf-8-sig"
    ) as f:

        for line in f:

            name = line.strip().strip('"').strip("'")

            if not name:
                continue

            # Support paths such as images/0001.jpg
            name = Path(name).name

            candidates = []

            if Path(name).suffix:

                candidates.append(
                    IMAGE_DIR / name
                )

            else:

                candidates = [
                    IMAGE_DIR / (name + ext)
                    for ext in EXTENSIONS
                ]

            found = next(
                (
                    path
                    for path in candidates
                    if path.exists()
                ),
                None
            )

            if found is None:

                print("[WARNING] Missing image:", name)

                continue

            files.append(found)

    # Remove duplicates while preserving order
    files = list(dict.fromkeys(files))

    return files


# ============================================================
# 6. CREATE TRAIN / VALIDATION / TEST SPLITS
# ============================================================

def create_splits():

    train_files = read_file_list(TRAIN_LIST)

    test_files = read_file_list(TEST_LIST)

    # Check train/test overlap
    train_names = {
        path.name for path in train_files
    }

    test_names = {
        path.name for path in test_files
    }

    overlap = train_names & test_names

    if overlap:

        raise ValueError(
            f"Train/Test overlap detected: {len(overlap)} images."
        )

    if not train_files or not test_files:

        raise ValueError(
            "Train or Test file list is empty."
        )

    # Reproducible split
    rng = random.Random(RANDOM_SEED)

    rng.shuffle(train_files)

    val_count = max(
        1,
        int(len(train_files) * VAL_RATIO)
    )

    val_files = train_files[:val_count]

    train_files = train_files[val_count:]

    splits = {

        "train": train_files,

        "val": val_files,

        "test": test_files

    }

    # Save split manifests for reproducibility
    manifest_dir = OUTPUT_DIR / "split_dataset"

    manifest_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for split, files in splits.items():

        with open(
            manifest_dir / f"{split}_files.txt",
            "w",
            encoding="utf-8"
        ) as f:

            for path in files:

                f.write(path.name + "\n")

    print("\n========== DATASET SPLIT ==========")

    for split, files in splits.items():

        print(f"{split.upper()}: {len(files)} images")

    return splits


# ============================================================
# 7. READ YOLO LABELS
# ============================================================

def read_labels(label_path):

    boxes = []

    class_labels = []

    if not label_path.exists():

        return boxes, class_labels

    with open(
        label_path,
        "r",
        encoding="utf-8-sig"
    ) as f:

        for line_number, line in enumerate(f, start=1):

            values = line.strip().split()

            if not values:
                continue

            if len(values) != 5:

                print(
                    f"[WARNING] Invalid label format: "
                    f"{label_path.name}, line {line_number}"
                )

                continue

            try:

                cls = int(float(values[0]))

                x, y, w, h = map(
                    float,
                    values[1:]
                )

            except ValueError:

                print(
                    f"[WARNING] Invalid label values: "
                    f"{label_path.name}"
                )

                continue

            if cls < 0 or w <= 0 or h <= 0:

                continue

            # Convert YOLO center format
            # to corner coordinates
            x1 = max(0.0, x - w / 2)

            y1 = max(0.0, y - h / 2)

            x2 = min(1.0, x + w / 2)

            y2 = min(1.0, y + h / 2)

            new_w = x2 - x1

            new_h = y2 - y1

            if new_w <= 0 or new_h <= 0:

                continue

            new_x = (x1 + x2) / 2

            new_y = (y1 + y2) / 2

            boxes.append([
                new_x,
                new_y,
                new_w,
                new_h
            ])

            class_labels.append(cls)

    return boxes, class_labels


# ============================================================
# 8. VALIDATE CLASS IDS
# ============================================================

def validate_class_ids(labels, class_names, filename):

    for cls in labels:

        if cls < 0 or cls >= len(class_names):

            raise ValueError(
                f"Invalid Class ID {cls} in {filename}. "
                f"Valid range: 0 - {len(class_names) - 1}"
            )


# ============================================================
# 9. SAVE YOLO LABELS
# ============================================================

def save_labels(path, boxes, class_labels):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        for box, cls in zip(boxes, class_labels):

            x, y, w, h = box

            f.write(
                f"{int(cls)} "
                f"{x:.6f} "
                f"{y:.6f} "
                f"{w:.6f} "
                f"{h:.6f}\n"
            )


# ============================================================
# 10. BILATERAL FILTER
# ============================================================

def denoise_image(image):

    return cv2.bilateralFilter(
        image,
        d=5,
        sigmaColor=40,
        sigmaSpace=40
    )


# ============================================================
# 11. CLAHE
# ============================================================

def apply_clahe(image):

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    result = cv2.merge((l, a, b))

    return cv2.cvtColor(
        result,
        cv2.COLOR_LAB2BGR
    )


# ============================================================
# 12. RESIZE + PADDING
# ============================================================

preprocess_transform = A.Compose(

    [

        A.LongestMaxSize(
            max_size=IMG_SIZE
        ),

        A.PadIfNeeded(
            min_height=IMG_SIZE,
            min_width=IMG_SIZE,
            border_mode=cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
            position="center"
        )

    ],

    bbox_params=A.BboxParams(

        format="yolo",

        label_fields=["class_labels"],

        min_visibility=0.0

    )
)


# ============================================================
# 13. DATA AUGMENTATION
# ============================================================

augmentation_transform = A.Compose(

    [

        # Slight rotation
        A.Rotate(
            limit=5,
            border_mode=cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
            p=0.3
        ),

        # Brightness and contrast
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.4
        ),

        # Mild Gaussian noise
        A.GaussNoise(
            var_limit=(2.0, 8.0),
            p=0.05
        ),

        # Slight blur
        A.GaussianBlur(
            blur_limit=(3, 3),
            p=0.1
        )

    ],

    bbox_params=A.BboxParams(

        format="yolo",

        label_fields=["class_labels"],

        min_visibility=0.25

    )
)


# ============================================================
# 14. DRAW BOUNDING BOX + CLASS NAME
# Supports Unicode Vietnamese
# Avoids overlapping labels
# Adds a right-side legend
# ============================================================

def draw_boxes(
    image,
    boxes,
    class_labels,
    class_names=None
):

    h, w = image.shape[:2]

    # Convert BGR to RGB
    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Load Unicode font
    # --------------------------------------------------------

    font_candidates = [

        Path("C:/Windows/Fonts/arial.ttf"),

        Path("C:/Windows/Fonts/segoeui.ttf"),

        Path("C:/Windows/Fonts/tahoma.ttf")

    ]

    font_path = next(
        (p for p in font_candidates if p.exists()),
        None
    )

    if font_path:

        font = ImageFont.truetype(
            str(font_path),
            15
        )

        small_font = ImageFont.truetype(
            str(font_path),
            13
        )

        title_font = ImageFont.truetype(
            str(font_path),
            19
        )

    else:

        font = ImageFont.load_default()

        small_font = ImageFont.load_default()

        title_font = ImageFont.load_default()

    # --------------------------------------------------------
    # Prepare legend entries and wrap long names
    # --------------------------------------------------------

    temp_image = Image.new("RGB", (10, 10))

    temp_draw = ImageDraw.Draw(temp_image)

    max_text_width = PANEL_WIDTH - 65

    def wrap_name(name, selected_font):

        words = name.split()

        lines = []

        current = ""

        for word in words:

            candidate = (
                current + " " + word
            ).strip()

            bbox = temp_draw.textbbox(
                (0, 0),
                candidate,
                font=selected_font
            )

            width = bbox[2] - bbox[0]

            if width <= max_text_width:

                current = candidate

            else:

                if current:
                    lines.append(current)

                current = word

        if current:
            lines.append(current)

        return lines or [name]

    legend_entries = []

    for index, cls in enumerate(class_labels):

        cls = int(cls)

        if (
            class_names is not None
            and 0 <= cls < len(class_names)
        ):

            name = class_names[cls]

        else:

            name = f"Class {cls}"

        legend_entries.append({
            "index": index + 1,
            "name": name,
            "lines": wrap_name(name, font)
        })

    # Calculate panel height
    legend_height = 65

    for entry in legend_entries:

        legend_height += (
            len(entry["lines"]) * 21 + 12
        )

    canvas_height = max(
        h,
        legend_height
    )

    canvas = Image.new(
        "RGB",
        (w + PANEL_WIDTH, canvas_height),
        (245, 245, 245)
    )

    canvas.paste(
        Image.fromarray(rgb),
        (0, 0)
    )

    draw = ImageDraw.Draw(canvas)

    # --------------------------------------------------------
    # Convert YOLO boxes to pixel coordinates
    # --------------------------------------------------------

    pixel_boxes = []

    for box in boxes:

        x, y, bw, bh = box

        x1 = int((x - bw / 2) * w)

        y1 = int((y - bh / 2) * h)

        x2 = int((x + bw / 2) * w)

        y2 = int((y + bh / 2) * h)

        # Clamp to image boundaries
        x1 = max(0, min(x1, w - 1))

        y1 = max(0, min(y1, h - 1))

        x2 = max(0, min(x2, w - 1))

        y2 = max(0, min(y2, h - 1))

        pixel_boxes.append(
            (x1, y1, x2, y2)
        )

    # --------------------------------------------------------
    # Check rectangle overlap
    # --------------------------------------------------------

    def intersects(a, b):

        return not (

            a[2] <= b[0] or

            a[0] >= b[2] or

            a[3] <= b[1] or

            a[1] >= b[3]

        )

    occupied_labels = []

    # --------------------------------------------------------
    # Draw bounding boxes and labels
    # --------------------------------------------------------

    for index, (bbox, cls) in enumerate(
        zip(pixel_boxes, class_labels)
    ):

        x1, y1, x2, y2 = bbox

        cls = int(cls)

        if (
            class_names is not None
            and 0 <= cls < len(class_names)
        ):

            class_name = class_names[cls]

        else:

            class_name = f"Class {cls}"

        # Draw green bounding box
        draw.rectangle(

            (x1, y1, x2, y2),

            outline=(0, 220, 0),

            width=2

        )

        # Shorten text only for the box label.
        # Full name remains in the right panel.

        display_name = class_name

        while display_name:

            text_bbox = draw.textbbox(
                (0, 0),
                display_name,
                font=font
            )

            text_width = (
                text_bbox[2] - text_bbox[0]
            )

            if text_width + 12 <= w:
                break

            display_name = display_name[:-1]

        if display_name != class_name:

            display_name = display_name.rstrip() + "..."

        text_bbox = draw.textbbox(
            (0, 0),
            display_name,
            font=font
        )

        text_width = (
            text_bbox[2] - text_bbox[0]
        )

        text_height = (
            text_bbox[3] - text_bbox[1]
        )

        label_width = text_width + 12

        label_height = text_height + 8

        # Candidate positions
        candidates = [

            # Above
            (x1, y1 - label_height - 3),

            # Below
            (x1, y2 + 3),

            # Right
            (x2 + 3, y1),

            # Left
            (x1 - label_width - 3, y1)

        ]

        selected_position = None

        for px, py in candidates:

            px = max(
                0,
                min(px, w - label_width)
            )

            py = max(
                0,
                min(py, h - label_height)
            )

            rect = (

                px,

                py,

                px + label_width,

                py + label_height

            )

            # Avoid overlapping previous labels
            if any(
                intersects(rect, old)
                for old in occupied_labels
            ):

                continue

            # Avoid covering other bounding boxes
            other_boxes = [

                b

                for j, b in enumerate(pixel_boxes)

                if j != index

            ]

            if any(
                intersects(rect, other)
                for other in other_boxes
            ):

                continue

            selected_position = (px, py)

            break

        # Draw label if free position exists
        if selected_position is not None:

            px, py = selected_position

            draw.rounded_rectangle(

                (

                    px,

                    py,

                    px + label_width,

                    py + label_height

                ),

                radius=3,

                fill=(0, 150, 0)

            )

            draw.text(

                (px + 6, py + 3),

                display_name,

                fill=(255, 255, 255),

                font=font

            )

            occupied_labels.append(

                (

                    px,

                    py,

                    px + label_width,

                    py + label_height

                )

            )

        else:

            # Use a compact numbered marker
            marker = f"#{index + 1}"

            marker_bbox = draw.textbbox(

                (0, 0),

                marker,

                font=small_font

            )

            mw = marker_bbox[2] - marker_bbox[0] + 8

            mh = marker_bbox[3] - marker_bbox[1] + 6

            mx = max(
                0,
                min(x1, w - mw)
            )

            my = max(
                0,
                min(y1, h - mh)
            )

            draw.rectangle(

                (mx, my, mx + mw, my + mh),

                fill=(0, 110, 0)

            )

            draw.text(

                (mx + 4, my + 2),

                marker,

                fill=(255, 255, 255),

                font=small_font

            )

    # --------------------------------------------------------
    # Draw right-side legend
    # --------------------------------------------------------

    panel_x = w

    draw.rectangle(

        (

            panel_x,

            0,

            w + PANEL_WIDTH,

            canvas_height

        ),

        fill=(245, 245, 245)

    )

    draw.text(

        (panel_x + 12, 15),

        "Detected Traffic Signs",

        fill=(20, 20, 20),

        font=title_font

    )

    draw.line(

        (

            panel_x + 10,

            45,

            w + PANEL_WIDTH - 10,

            45

        ),

        fill=(180, 180, 180),

        width=1

    )

    y_offset = 58

    for entry in legend_entries:

        index = entry["index"]

        lines = entry["lines"]

        draw.text(

            (panel_x + 12, y_offset),

            f"#{index}",

            fill=(0, 130, 0),

            font=small_font

        )

        draw.multiline_text(

            (panel_x + 48, y_offset),

            "\n".join(lines),

            fill=(30, 30, 30),

            font=font,

            spacing=3

        )

        y_offset += len(lines) * 21 + 12

    # Convert back to OpenCV BGR
    return cv2.cvtColor(

        np.array(canvas),

        cv2.COLOR_RGB2BGR

    )


# ============================================================
# 15. SAVE IMAGE + LABEL
# ============================================================

def save_sample(
    image,
    boxes,
    labels,
    image_path,
    label_path
):

    image_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(image_path),
        image
    )

    save_labels(
        label_path,
        boxes,
        labels
    )


# ============================================================
# 16. CROP ROI FOR CNN / MOBILENET
# ============================================================

def save_roi(
    image,
    boxes,
    labels,
    split,
    filename,
    suffix=""
):

    height, width = image.shape[:2]

    for index, (box, cls) in enumerate(
        zip(boxes, labels)
    ):

        x, y, bw, bh = box

        x1 = int((x - bw / 2) * width)

        y1 = int((y - bh / 2) * height)

        x2 = int((x + bw / 2) * width)

        y2 = int((y + bh / 2) * height)

        x1 = max(0, x1)

        y1 = max(0, y1)

        x2 = min(width, x2)

        y2 = min(height, y2)

        if x2 <= x1 or y2 <= y1:

            continue

        crop = image[y1:y2, x1:x2]

        if (
            crop.shape[0] < 8
            or crop.shape[1] < 8
        ):

            continue

        class_dir = (

            OUTPUT_DIR

            / "classification"

            / split

            / f"class_{cls}"

        )

        class_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        name = (

            f"{Path(filename).stem}"

            f"_{index}{suffix}.jpg"

        )

        cv2.imwrite(
            str(class_dir / name),
            crop
        )


# ============================================================
# 17. SAVE COMPARISON VISUALIZATION
# ============================================================

def save_visualization(

    original,

    denoised,

    enhanced,

    processed,

    boxes,

    labels,

    augmented=None,

    aug_boxes=None,

    aug_labels=None,

    filename="comparison.png"

):

    images = [

        original,

        denoised,

        enhanced,

        draw_boxes(
            processed,
            boxes,
            labels,
            CLASS_NAMES
        )

    ]

    titles = [

        "Original",

        "Bilateral Filter",

        "CLAHE",

        "Resize + Padding"

    ]

    if augmented is not None:

        images.append(

            draw_boxes(

                augmented,

                aug_boxes,

                aug_labels,

                CLASS_NAMES

            )

        )

        titles.append(
            "Augmentation + BBox"
        )

    # Each visualization may have a legend panel
    # and therefore a different aspect ratio.
    fig, axes = plt.subplots(

        1,

        len(images),

        figsize=(24, 7)

    )

    for ax, img, title in zip(
        axes,
        images,
        titles
    ):

        ax.imshow(

            cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

        )

        ax.set_title(
            title,
            fontsize=13
        )

        ax.axis("off")

    plt.tight_layout()

    save_path = (
        OUTPUT_DIR
        / "visualization"
        / filename
    )

    plt.savefig(

        str(save_path),

        dpi=150,

        bbox_inches="tight"

    )

    plt.close(fig)


# ============================================================
# 18. PROCESS DATASET
# ============================================================

def process_dataset():

    splits = create_splits()

    total_processed = 0

    total_augmented = 0

    total_roi = 0

    total_missing_labels = 0

    print("\n========== START PREPROCESSING ==========")

    for split, image_files in splits.items():

        print(f"\nProcessing {split.upper()}...")

        for image_path in tqdm(image_files):

            filename = image_path.name

            label_path = (

                LABEL_DIR

                / f"{image_path.stem}.txt"

            )

            # Read image
            original = cv2.imread(
                str(image_path)
            )

            if original is None:

                print(
                    "[WARNING] Cannot read:",
                    filename
                )

                continue

            # Read YOLO labels
            if not label_path.exists():

                total_missing_labels += 1

            boxes, labels = read_labels(
                label_path
            )

            validate_class_ids(
                labels,
                CLASS_NAMES,
                filename
            )

            # --------------------------------------------
            # 1. Bilateral Filter
            # --------------------------------------------

            denoised = denoise_image(
                original
            )

            # --------------------------------------------
            # 2. CLAHE
            # --------------------------------------------

            enhanced = apply_clahe(
                denoised
            )

            # --------------------------------------------
            # 3. Resize + Padding
            # --------------------------------------------

            result = preprocess_transform(

                image=enhanced,

                bboxes=boxes,

                class_labels=labels

            )

            processed = result["image"]

            processed_boxes = result["bboxes"]

            processed_labels = result["class_labels"]

            # --------------------------------------------
            # 4. Save processed YOLO data
            # --------------------------------------------

            save_sample(

                processed,

                processed_boxes,

                processed_labels,

                OUTPUT_DIR
                / "processed"
                / "images"
                / split
                / filename,

                OUTPUT_DIR
                / "processed"
                / "labels"
                / split
                / f"{image_path.stem}.txt"

            )

            # --------------------------------------------
            # 5. Generate ROI for CNN / MobileNet
            # --------------------------------------------

            save_roi(

                processed,

                processed_boxes,

                processed_labels,

                split,

                filename

            )

            total_roi += len(processed_boxes)

            # --------------------------------------------
            # 6. Augmentation: TRAIN ONLY
            # --------------------------------------------

            preview_image = None

            preview_boxes = None

            preview_labels = None

            if split == "train":

                for aug_index in range(
                    AUGMENT_COPIES
                ):

                    aug_result = augmentation_transform(

                        image=processed,

                        bboxes=processed_boxes,

                        class_labels=processed_labels

                    )

                    aug_image = aug_result["image"]

                    aug_boxes = aug_result["bboxes"]

                    aug_labels = aug_result["class_labels"]

                    # Validate class IDs remain unchanged
                    validate_class_ids(
                        aug_labels,
                        CLASS_NAMES,
                        filename
                    )

                    aug_name = (

                        f"{image_path.stem}"

                        f"_aug{aug_index + 1}.jpg"

                    )

                    # Save augmented YOLO data
                    save_sample(

                        aug_image,

                        aug_boxes,

                        aug_labels,

                        OUTPUT_DIR
                        / "augmented"
                        / "images"
                        / "train"
                        / aug_name,

                        OUTPUT_DIR
                        / "augmented"
                        / "labels"
                        / "train"
                        / f"{Path(aug_name).stem}.txt"

                    )

                    # Generate ROI for augmented data
                    save_roi(

                        aug_image,

                        aug_boxes,

                        aug_labels,

                        "train",

                        aug_name,

                        suffix=f"_aug{aug_index + 1}"

                    )

                    total_augmented += 1

                    total_roi += len(aug_boxes)

                    # Keep first augmentation for visualization
                    if aug_index == 0:

                        preview_image = aug_image

                        preview_boxes = aug_boxes

                        preview_labels = aug_labels

            # --------------------------------------------
            # 7. Save first 5 comparison images
            # --------------------------------------------

            if total_processed < 5:

                save_visualization(

                    original,

                    denoised,

                    enhanced,

                    processed,

                    processed_boxes,

                    processed_labels,

                    preview_image,

                    preview_boxes,

                    preview_labels,

                    f"comparison_{total_processed + 1}.png"

                )

            total_processed += 1

    # --------------------------------------------
    # Summary
    # --------------------------------------------

    print("\n========== PREPROCESSING COMPLETED ==========")

    print("Processed images:", total_processed)

    print("Augmented images:", total_augmented)

    print("Classification ROI:", total_roi)

    print("Missing label files:", total_missing_labels)

    return splits


# ============================================================
# 19. BUILD FINAL YOLO DATASET
# ============================================================

def build_final_dataset():

    final_dir = OUTPUT_DIR / "yolo_final"

    print("\n========== BUILD FINAL YOLO DATASET ==========")

    for split in ["train", "val", "test"]:

        img_out = final_dir / "images" / split

        lbl_out = final_dir / "labels" / split

        img_out.mkdir(
            parents=True,
            exist_ok=True
        )

        lbl_out.mkdir(
            parents=True,
            exist_ok=True
        )

        sources = [

            OUTPUT_DIR / "processed"

        ]

        # Add augmented images to TRAIN only
        if split == "train":

            sources.append(
                OUTPUT_DIR / "augmented"
            )

        for source in sources:

            img_dir = (
                source / "images" / split
            )

            label_dir = (
                source / "labels" / split
            )

            if not img_dir.exists():
                continue

            for img in img_dir.iterdir():

                if img.suffix.lower() not in EXTENSIONS:

                    continue

                destination_image = (
                    img_out / img.name
                )

                destination_label = (
                    lbl_out / f"{img.stem}.txt"
                )

                shutil.copy2(
                    img,
                    destination_image
                )

                source_label = (
                    label_dir / f"{img.stem}.txt"
                )

                if source_label.exists():

                    shutil.copy2(
                        source_label,
                        destination_label
                    )

                else:

                    # YOLO permits an empty label file
                    destination_label.write_text(
                        "",
                        encoding="utf-8"
                    )

        print(
            f"{split.upper()} dataset created."
        )

    print(
        "[INFO] Final dataset:",
        final_dir
    )

    return final_dir


# ============================================================
# 20. CREATE YOLO DATA.YAML
# ============================================================

def create_yolo_yaml():

    names = CLASS_NAMES

    config = {

        "path": str(
            (OUTPUT_DIR / "yolo_final").resolve()
        ),

        "train": "images/train",

        "val": "images/val",

        "test": "images/test",

        "nc": len(names),

        "names": names

    }

    yaml_path = OUTPUT_DIR / "data.yaml"

    with open(

        yaml_path,

        "w",

        encoding="utf-8"

    ) as f:

        yaml.safe_dump(

            config,

            f,

            allow_unicode=True,

            sort_keys=False

        )

    print("\n[INFO] data.yaml created:", yaml_path)


# ============================================================
# 21. PRINT FINAL SUMMARY
# ============================================================

def print_summary():

    print("\n")

    print("=" * 55)

    print("          TASK 2 - FINAL SUMMARY")

    print("=" * 55)

    print("Project directory:", PROJECT_DIR)

    print("Dataset directory:", DATASET_DIR)

    print("Output directory:", OUTPUT_DIR)

    print("Language:", LANGUAGE)

    print("Image size:", f"{IMG_SIZE} x {IMG_SIZE}")

    print("Validation ratio:", VAL_RATIO)

    print("Augmentation copies:", AUGMENT_COPIES)

    print("Number of classes:", len(CLASS_NAMES))

    print("-" * 55)

    print("Processed images:",
          OUTPUT_DIR / "processed")

    print("Augmented images:",
          OUTPUT_DIR / "augmented")

    print("Classification ROI:",
          OUTPUT_DIR / "classification")

    print("Visualizations:",
          OUTPUT_DIR / "visualization")

    print("Final YOLO dataset:",
          OUTPUT_DIR / "yolo_final")

    print("YOLO configuration:",
          OUTPUT_DIR / "data.yaml")

    print("=" * 55)

    print("[SUCCESS] ALL TASK 2 OPERATIONS COMPLETED!")


# ============================================================
# 22. MAIN
# ============================================================

def _build_transforms(img_size: int):
    global preprocess_transform
    preprocess_transform = A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
                position="center",
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.0,
        ),
    )


def main():
    global IMG_SIZE, VAL_RATIO, AUGMENT_COPIES, CLASS_NAMES

    parser = argparse.ArgumentParser(description="Preprocess Vietnamese Traffic Signs Dataset for YOLO")
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE, help="Kích thước ảnh chuẩn hóa (mặc định 800)")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="Tỷ lệ tập validation (mặc định 0.15)")
    parser.add_argument(
        "--augment-copies",
        type=int,
        default=AUGMENT_COPIES,
        help="Số bản tăng cường offline cho mỗi ảnh train (mặc định 0 để tránh double-augmentation với YOLO)",
    )
    args = parser.parse_args()

    IMG_SIZE = args.imgsz
    VAL_RATIO = args.val_ratio
    AUGMENT_COPIES = max(0, args.augment_copies)
    _build_transforms(IMG_SIZE)

    print("\n")

    print("=" * 55)

    print("     VIETNAMESE TRAFFIC SIGN PREPROCESSING")

    print("=" * 55)

    # 1. Verify dataset
    check_dataset()

    # 2. Load class names
    CLASS_NAMES = load_class_names(
        LANGUAGE
    )

    # 3. Create directories
    create_directories()

    # 4. Process images and labels
    process_dataset()

    # 5. Build final YOLO dataset
    build_final_dataset()

    # 6. Create data.yaml
    create_yolo_yaml()

    # 7. Print summary
    print_summary()


if __name__ == "__main__":

    main()
