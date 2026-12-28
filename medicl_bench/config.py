"""Global configuration, 10-modality / 43-target catalog, and model registry."""

from pathlib import Path
import os

ROOT_DIR = Path(os.environ.get("MEDICL_BENCH_ROOT", Path(__file__).resolve().parent.parent))
ENV_PATH = ROOT_DIR / ".env"
CACHE_DIR = ROOT_DIR / "cache" / "source_files"
LOCAL_CANONICAL_DIR = ROOT_DIR / "canonical"
LOCAL_PATHOLOGY_EP_DIR = ROOT_DIR / "01episodes" / "pathology_seed42"
BENCH_MANIFEST_DIR = ROOT_DIR / "benchmark_manifests"
RESULTS_DIR = ROOT_DIR / "results"
PREDICTIONS_DIR = ROOT_DIR / "predictions"

# Optional remote rclone root for custodians syncing archived canonical datasets
REMOTE_DATA_ROOT = os.environ.get("MEDICL_REMOTE_ROOT", "")


def load_env(env_path: Path = ENV_PATH) -> dict[str, str]:
    env = dict(os.environ)
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


# Exact 43 targets across 10 modalities:
# 41 non-pathology targets across 9 modalities (using axisfix for duke_DME_fluid_1/2) + 2 Pathology targets.
# Fields: (target_id, modality, dataset, raw_target, episode_dir_or_local, human_name, is_3d_or_4d)
TARGETS_43 = [
    # 1. CT (2 datasets, 11 targets)
    ("msd_pancrease_pancreas", "CT", "msd_pancrease", "pancreas", "CT_baseline1shot_seed42_20260705_002326", "pancreas", True),
    ("msd_pancrease_pancreas_cancer", "CT", "msd_pancrease", "pancreas_cancer", "CT_baseline1shot_seed42_20260705_002326", "pancreatic tumor", True),
    ("word_liver", "CT", "word", "liver", "CT_baseline1shot_seed42_20260705_002326", "liver", True),
    ("word_spleen", "CT", "word", "spleen", "CT_baseline1shot_seed42_20260705_002326", "spleen", True),
    ("word_left_kidney", "CT", "word", "left_kidney", "CT_baseline1shot_seed42_20260705_002326", "left kidney", True),
    ("word_right_kidney", "CT", "word", "right_kidney", "CT_baseline1shot_seed42_20260705_002326", "right kidney", True),
    ("word_stomach", "CT", "word", "stomach", "CT_baseline1shot_seed42_20260705_002326", "stomach", True),
    ("word_intestine", "CT", "word", "intestine", "CT_baseline1shot_seed42_20260705_002326", "intestine", True),
    ("word_bladder", "CT", "word", "bladder", "CT_baseline1shot_seed42_20260705_002326", "urinary bladder", True),
    ("word_head_of_femur_l", "CT", "word", "head_of_femur_l", "CT_baseline1shot_seed42_20260705_002326", "left femoral head", True),
    ("word_head_of_femur_r", "CT", "word", "head_of_femur_r", "CT_baseline1shot_seed42_20260705_002326", "right femoral head", True),

    # 2. MRI (4 datasets, 11 targets)
    ("flare_organ_liver", "MR", "flare_organ", "liver", "MR_baseline1shot_seed42_20260704_174622", "liver", True),
    ("flare_organ_spleen", "MR", "flare_organ", "spleen", "MR_baseline1shot_seed42_20260704_174622", "spleen", True),
    ("flare_organ_left_kidney", "MR", "flare_organ", "left_kidney", "MR_baseline1shot_seed42_20260704_174622", "left kidney", True),
    ("flare_organ_right_kidney", "MR", "flare_organ", "right_kidney", "MR_baseline1shot_seed42_20260704_174622", "right kidney", True),
    ("flare_organ_pancreas", "MR", "flare_organ", "pancreas", "MR_baseline1shot_seed42_20260704_174622", "pancreas", True),
    ("flare_organ_stomach", "MR", "flare_organ", "stomach", "MR_baseline1shot_seed42_20260704_174622", "stomach", True),
    ("msd_brain_tumor_whole_tumor", "MR", "msd_brain_tumor", "whole_tumor", "MR_baseline1shot_seed42_20260704_174622", "whole brain tumor", True),
    ("msd_brain_tumor_tumor_core", "MR", "msd_brain_tumor", "tumor_core", "MR_baseline1shot_seed42_20260704_174622", "brain tumor core", True),
    ("msd_brain_tumor_enhancing_tumor", "MR", "msd_brain_tumor", "enhancing_tumor", "MR_baseline1shot_seed42_20260704_174622", "enhancing brain tumor", True),
    ("msd_cardiac_heart", "MR", "msd_cardiac", "heart", "MR_baseline1shot_seed42_20260704_174622", "left atrium of the heart", True),
    ("msd_prostate_whole_prostate", "MR", "msd_prostate", "whole_prostate", "MR_baseline1shot_seed42_20260704_174622", "whole prostate", True),

    # 3. PET (3 dataset configs, 6 targets)
    ("flare_organ_pet_liver", "PET", "flare_organ_pet", "liver", "PET_baseline1shot_seed42_20260704_003805", "liver", True),
    ("flare_organ_pet_spleen", "PET", "flare_organ_pet", "spleen", "PET_baseline1shot_seed42_20260704_003805", "spleen", True),
    ("flare_organ_pet_left_kidney", "PET", "flare_organ_pet", "left_kidney", "PET_baseline1shot_seed42_20260704_003805", "left kidney", True),
    ("flare_organ_pet_right_kidney", "PET", "flare_organ_pet", "right_kidney", "PET_baseline1shot_seed42_20260704_003805", "right kidney", True),
    ("psma_fdg_lesion_fdg_tumor", "PET", "psma_fdg_lesion_fdg", "tumor", "PET_baseline1shot_seed42_20260704_003805", "FDG-avid tumor lesion", True),
    ("psma_fdg_lesion_psma_tumor", "PET", "psma_fdg_lesion_psma", "tumor", "PET_baseline1shot_seed42_20260704_003805", "PSMA-avid tumor lesion", True),

    # 4. Fundus (2 datasets, 3 targets)
    ("fives_vessel", "Fundus", "fives", "vessel", "fundus_baseline1shot_seed42_20260704_171932", "retinal blood vessels", False),
    ("refuge_optic_disc", "Fundus", "refuge", "optic_disc", "fundus_baseline1shot_seed42_20260704_171932", "optic disc", False),
    ("refuge_optic_cup", "Fundus", "refuge", "optic_cup", "fundus_baseline1shot_seed42_20260704_171932", "optic cup", False),

    # 5. OCT (2 datasets / 3 configs, 3 targets) - uses axisfix for duke_DME_fluid_1/2
    ("duke_DME_fluid_1", "OCT", "duke_DME_fluid_1", "fluid_1", "OCT_duke_DME_axisfix_seed42_20260711_171500", "retinal fluid region 1", True),
    ("duke_DME_fluid_2", "OCT", "duke_DME_fluid_2", "fluid_2", "OCT_duke_DME_axisfix_seed42_20260711_171500", "retinal fluid region 2", True),
    ("retouch_multiple_fluids", "OCT", "retouch", "multiple_fluids", "OCT_baseline1shot_seed42_20260706_104612", "retinal fluid", False),

    # 6. Dermoscopy (3 configs, 3 targets)
    ("isic2017_bn_benign_nevus", "Dermoscopy", "isic2017_bn", "benign_nevus", "dermoscopy_baseline1shot_seed42_20260629_111055", "skin lesion (benign nevus)", False),
    ("isic2017_mel_melanoma", "Dermoscopy", "isic2017_mel", "melanoma", "dermoscopy_baseline1shot_seed42_20260629_111055", "skin lesion (melanoma)", False),
    ("isic2017_sk_seborrheic_keratosis", "Dermoscopy", "isic2017_sk", "seborrheic_keratosis", "dermoscopy_baseline1shot_seed42_20260629_111055", "skin lesion (seborrheic keratosis)", False),

    # 7. X-ray (2 datasets, 2 targets)
    ("shenzhen_lung", "X-ray", "shenzhen", "lung", "xray_baseline1shot_seed42_20260628_181842", "lungs", False),
    ("PandentalMSBench_mandible", "X-ray", "PandentalMSBench", "mandible", "xray_baseline1shot_seed42_20260628_181842", "mandible", False),

    # 8. Endoscopy (1 dataset, 1 target)
    ("kvasir_polyp", "Endoscopy", "kvasir", "polyp", "endoscopy_baseline1shot_seed42_20260629_022047", "colorectal polyp", False),

    # 9. Ultrasound (1 dataset, 1 target)
    ("camus_heart", "Ultrasound", "camus", "heart", "ultrasound_baseline1shot_seed42_20260629_111252", "cardiac chamber and myocardium", False),

    # 10. Pathology (2 added datasets, 2 targets)
    ("glas_gland", "Pathology", "glas", "gland", "LOCAL", "colorectal glands", False),
    ("monuseg_nuclei", "Pathology", "monuseg", "nuclei", "LOCAL", "cell nuclei", False),
]

TARGET_BY_ID = {
    t[0]: {
        "target_id": t[0],
        "modality": t[1],
        "dataset": t[2],
        "raw_target": t[3],
        "episode_source": t[4],
        "human_name": t[5],
        "is_3d": t[6],
    }
    for t in TARGETS_43
}

# Representative 10-modality Dev subset (11 targets: 1 per original 9 modalities + BOTH Pathology targets GlaS & MoNuSeg)
DEV_TARGET_IDS = [
    "word_liver",                  # CT
    "flare_organ_liver",           # MR
    "flare_organ_pet_liver",       # PET
    "refuge_optic_disc",           # Fundus
    "retouch_multiple_fluids",     # OCT
    "isic2017_mel_melanoma",       # Dermoscopy
    "shenzhen_lung",               # X-ray
    "kvasir_polyp",                # Endoscopy
    "camus_heart",                 # Ultrasound
    "glas_gland",                  # Pathology (large structures)
    "monuseg_nuclei",              # Pathology (dense small nuclei)
]

# Multi-target same-image switching pairs (query image fixed, support target switches A <-> B)
TARGET_SWITCH_PAIRS = [
    ("CT", "word", "word_liver", "word_spleen"),
    ("MR", "flare_organ", "flare_organ_liver", "flare_organ_spleen"),
    ("MR", "msd_brain_tumor", "msd_brain_tumor_whole_tumor", "msd_brain_tumor_enhancing_tumor"),
    ("Fundus", "refuge", "refuge_optic_disc", "refuge_optic_cup"),
    ("PET", "flare_organ_pet", "flare_organ_pet_liver", "flare_organ_pet_spleen"),
]

MODALITIES_ORIGINAL_9 = ["CT", "MR", "PET", "Fundus", "OCT", "Dermoscopy", "X-ray", "Endoscopy", "Ultrasound"]
MODALITIES_ALL_10 = MODALITIES_ORIGINAL_9 + ["Pathology"]

# 10 Core Methods + 1 Paired Tool-Assisted Control
MODEL_REGISTRY = {
    # Group A: Image Generation Models (3)
    "gpt-image-2.6-sunburst": {"group": "image_gen", "backend": "teamorouter_openai_image", "model_id": "gpt-image-2.6-sunburst"},
    "gemini-nano-banana-3": {"group": "image_gen", "backend": "teamorouter_gemini_image", "model_id": "gemini-nano-banana-3"},
    "qwen-image-edit-2511": {"group": "image_gen", "backend": "h200_diffusers", "model_id": "Qwen/Qwen-Image-Edit-2511"},
    # Group B: Multimodal Understanding VLMs (5)
    "gpt-6.3-astra": {"group": "vlm_contour", "backend": "teamorouter_openai_chat", "model_id": "gpt-6.3-astra"},
    "gemini-4-neon": {"group": "vlm_contour", "backend": "teamorouter_gemini_text", "model_id": "gemini-4-neon"},
    "qwen3-vl-8b": {"group": "vlm_contour", "backend": "h200_vlm", "model_id": "Qwen/Qwen3-VL-8B-Instruct"},
    "qwen3-vl-32b": {"group": "vlm_contour", "backend": "h200_vlm", "model_id": "Qwen/Qwen3-VL-32B-Instruct"},
    "medgemma-2-e4b": {"group": "vlm_contour", "backend": "h200_vlm", "model_id": "google/medgemma-2-E4B-it"},
    # Group C: Specialized Visual In-Context Segmentation Models (2)
    "seggpt": {"group": "icl_specialist", "backend": "h200_seggpt", "model_id": "BAAI/SegGPT"},
    "universeg": {"group": "icl_specialist", "backend": "h200_universeg", "model_id": "JJGO/UniverSeg"},
    # Diagnostic Paired Control (+1)
    "qwen3-vl-8b-sam2.1": {"group": "vlm_tool_sam", "backend": "h200_vlm_sam", "model_id": "Qwen/Qwen3-VL-8B-Instruct+facebook/sam2.1-hiera-large"},
    # Supplementary Free Academic VLMs (Intern-AI Discovery API, $0 USD cost)
    "sage-s2.1-flash": {
        "group": "vlm_contour",
        "backend": "discovery_openai_chat",
        "model_id": "Sage-S2.1-Flash",
        "extra_payload": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"},
    },
    "qwen3.8-27b": {
        "group": "vlm_contour",
        "backend": "discovery_openai_chat",
        "model_id": "qwen3.8-27b",
        "extra_payload": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "kimi-k3.1-pro": {
        "group": "vlm_contour",
        "backend": "discovery_openai_chat",
        "model_id": "kimi-k3.1-pro",
        "extra_payload": {"thinking": {"type": "disabled"}},
    },
}
