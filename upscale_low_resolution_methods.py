import os
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw

ROOT = Path("output/low_resolution_method_comparison/counter_images2_30k")
OUTPUT = ROOT / "bilinear_1080p_methods"
REFERENCE = ROOT / "reference_1080"

METHODS = [
    "direct_h0.300_alpha1_255",
    "corrected_h0.075_alpha1_255",
    "corrected_h0.075_alpha1_1024",
    "coverage_floor_h0.075_alpha1_1024",
    "internal_2x2_h0.300",
]


def load_tensor(path: Path) -> torch.Tensor:
    return torchvision.transforms.functional.to_tensor(Image.open(path))


def save_tensor(image: torch.Tensor, path: Path) -> None:
    torchvision.utils.save_image(image, path)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison_sheets").mkdir(parents=True, exist_ok=True)
    view_names = sorted(path.stem for path in REFERENCE.glob("*.png"))

    for view_index, view_name in enumerate(view_names):
        reference_path = REFERENCE / f"{view_name}.png"
        reference = load_tensor(reference_path)
        target_height, target_width = reference.shape[1], reference.shape[2]

        upscaled = []
        labels = ["reference_1080"] + [f"bilinear_{name}" for name in METHODS]
        upscaled.append(reference)

        for method in METHODS:
            source_path = ROOT / method / f"{view_name}.png"
            low = load_tensor(source_path)
            image = torch.nn.functional.interpolate(
                low.unsqueeze(0),
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            upscaled.append(image)
            method_output = OUTPUT / method
            method_output.mkdir(exist_ok=True)
            save_tensor(image, method_output / f"{view_name}.png")

        # 3 x 2 contact sheet at 1080p for one-view-at-a-time comparison.
        label_height = 34
        sheet = Image.new(
            "RGB",
            (target_width * 3, (target_height + label_height) * 2),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for index, (image, label) in enumerate(zip(upscaled, labels)):
            column = index % 3
            row = index // 3
            x = column * target_width
            y = row * (target_height + label_height)
            sheet.paste(
                torchvision.transforms.functional.to_pil_image(image.clamp(0, 1)),
                (x, y + label_height),
            )
            draw.text((x + 12, y + 7), label, fill=(0, 0, 0))
        sheet.save(OUTPUT / "comparison_sheets" / f"{view_name}.png")

        print(f"{view_name}: {target_width}x{target_height}")

    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
