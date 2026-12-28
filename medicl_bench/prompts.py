"""Unified prompt templates for VLM contour segmentation and image-generation mask synthesis."""

from __future__ import annotations

VLM_JSON_SCHEMA_SPEC = (
    "Return ONLY a single valid JSON object (no prose before or after) with the exact schema:\n"
    '{"regions": [{"exterior": [[x1, y1], [x2, y2], ...], "holes": [[[hx1, hy1], ...]]}]}\n'
    "Rules:\n"
    "- Coordinates are integers in [0, 1000] where x=0 is left, x=1000 is right, y=0 is top, y=1000 is bottom.\n"
    "- Use multiple entries in \"regions\" if the target has multiple disconnected components.\n"
    "- Put interior background cavities inside \"holes\" (or use [] if there are no holes).\n"
    "- Keep contours concise: 12 to 24 key vertices per polygon and at most 30 regions total (do NOT emit dense step-by-step coordinate loops).\n"
    "- Trace tight, accurate boundaries around every instance of the target.\n"
    "- If the target is absent, return {\"regions\": []}."
)


def build_vlm_system_prompt() -> str:
    return (
        "You are a precise medical image segmentation model. "
        "Given optional support image-mask examples and a query medical image, "
        "output pixel-accurate segmentation contours strictly in the requested JSON format."
    )


def build_vlm_task_instruction(
    modality: str,
    target_human_name: str,
    shot: int,
    prompt_mode: str = "named",
    control_mode: str = "standard",
) -> str:
    """Build deterministic task instruction for VLM multi-polygon segmentation.

    prompt_mode:
      - 'named': includes modality + target name (evaluates semantic prior + visual ICL)
      - 'example_defined': omits target name; target is defined solely by the white regions in support masks
    control_mode:
      - 'standard': normal image-mask pairs
      - 'shuffled_pair': support images and masks are mismatched (same prompt as standard!)
      - 'mask_only': only support masks are shown (no support images)
    """
    if shot == 0:
        if prompt_mode == "example_defined":
            raise ValueError("0-shot is undefined under example_defined prompt_mode")
        header = (
            f"Segment the {target_human_name} in the following {modality} medical query image."
        )
    else:
        if control_mode == "mask_only":
            example_desc = (
                f"You are given {shot} reference binary segmentation mask(s) (white = foreground, black = background) "
                "showing typical target shapes, followed by a query medical image."
            )
        else:
            example_desc = (
                f"You are given {shot} in-context example pair(s). Each pair consists of a support medical image "
                "immediately followed by its binary segmentation mask (white = foreground target, black = background). "
                "The final image is the query medical image to segment."
            )
        if prompt_mode == "named":
            header = (
                f"{example_desc}\n"
                f"Task: Following the exact segmentation rule demonstrated in the example(s), "
                f"segment the {target_human_name} in the query {modality} image."
            )
        elif prompt_mode == "example_defined":
            header = (
                f"{example_desc}\n"
                "Task: Identify what anatomical or pathological structure is marked in WHITE in the example mask(s), "
                "and segment the exact corresponding structure in the query image."
            )
        else:
            raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    return f"{header}\n\n{VLM_JSON_SCHEMA_SPEC}"


def build_image_gen_instruction(
    modality: str,
    target_human_name: str,
    shot: int,
    prompt_mode: str = "named",
    control_mode: str = "standard",
) -> str:
    """Build deterministic instruction for image-generation models outputting a binary BW mask image."""
    mask_spec = (
        "Output ONLY a crisp binary segmentation mask image spatially aligned pixel-for-pixel with the query image: "
        "pure white (#FFFFFF) for the foreground target, pure black (#000000) for the background. "
        "Do NOT overlay the original medical image, do NOT add text, borders, grids, or labels, "
        "and preserve the exact geometry, aspect ratio, and framing of the query image."
    )
    if shot == 0:
        if prompt_mode == "example_defined":
            raise ValueError("0-shot is undefined under example_defined prompt_mode")
        return (
            f"The provided image is a {modality} medical query image. "
            f"Generate the binary segmentation mask of the {target_human_name} in this query image.\n"
            f"{mask_spec}"
        )

    if control_mode == "mask_only":
        prefix = (
            f"The first {shot} image(s) are reference binary segmentation masks (white = foreground, black = background). "
            f"Image #{shot + 1} (the LAST image) is the query medical image."
        )
    else:
        pair_desc = ", ".join(
            f"(Image {2*i+1} = Support Image {i+1}, Image {2*i+2} = Support Mask {i+1})"
            for i in range(shot)
        )
        prefix = (
            f"The provided images are ordered as follows: {pair_desc}, "
            f"and Image {2*shot+1} (the LAST image) is the Query Medical Image."
        )

    if prompt_mode == "named":
        task = (
            f"Learn the segmentation rule from the support image-mask pair(s) and generate the binary mask "
            f"of the {target_human_name} for the Query {modality} Image (the LAST image)."
        )
    elif prompt_mode == "example_defined":
        task = (
            "Identify what structure is highlighted in white in the support mask(s) relative to the support image(s), "
            "and generate the binary mask of the corresponding structure for the Query Image (the LAST image)."
        )
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

    return f"{prefix}\n{task}\n{mask_spec}"
