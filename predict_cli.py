from __future__ import annotations

import argparse
from pathlib import Path

from plant_disease_model import DEFAULT_LABELS_PATH, DEFAULT_MODEL_PATH, DEFAULT_TRAIN_DIR, load_model, open_image, predict_image


def parse_args():
    parser = argparse.ArgumentParser(description="Run plant disease prediction on a local image.")
    parser.add_argument("image", type=Path, help="Path to the leaf image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to the trained .pth file")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR, help="Train directory used for class order")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH, help="Optional class_names.txt file")
    parser.add_argument("--top-k", type=int, default=5, help="Show top K predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    model, class_names, device = load_model(
        model_path=args.model,
        train_dir=args.train_dir,
        labels_path=args.labels,
    )
    image = open_image(args.image)
    predictions = predict_image(image, model, class_names, device=device, top_k=args.top_k)

    print(f"Image: {args.image}")
    for index, item in enumerate(predictions, start=1):
        print(f"{index}. {item['label']} -> {item['probability']:.2%}")


if __name__ == "__main__":
    main()
