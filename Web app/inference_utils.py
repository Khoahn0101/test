"""
Utility helpers for running the full pipeline on web:
1) Feature extraction from raw video using finetuned VideoMAE (vit-b / vit-h / vit-g)
2) AMA inference on extracted features with different necks (identity / SPPF)
"""
import os
import sys
import logging
from typing import Tuple, List
import yaml
import glob

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Setup logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('[DEBUG] %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# Add paths for AMA and feature extraction code
BASE_DIR = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(BASE_DIR, '../AMA'))
sys.path.insert(0, os.path.join(BASE_DIR, '../feature_extraction'))

from libs.core import load_config
from libs.modeling import make_meta_arch

from models.modeling_feature import (
    vit_base_patch16_224,
    vit_huge_patch16_224,
    vit_giant_patch14_224,
)
import utils as fe_utils


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

# Feature extraction models (VideoMAE finetuned checkpoints)
FEATURE_MODELS = {
    'vitb': {
        'name': 'ViT-Base',
        'builder': vit_base_patch16_224,
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/feature_extraction/weights/old/vitb_ft.pth/checkpoint-best.pth',
        'num_classes': 16,
    },
    'vith': {
        'name': 'ViT-Huge',
        'builder': vit_huge_patch16_224,
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/feature_extraction/weights/old/vith_ft.pth/checkpoint-best.pth',
        'num_classes': 16,
    },
    'vitg': {
        'name': 'ViT-Giant',
        'builder': vit_giant_patch14_224,
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/feature_extraction/weights/old/vitg_ft.pth/checkpoint-best.pth',
        'num_classes': 16,  # original class count (we only need features)
    },
}

# AMA models (backbone + neck)
AMA_MODELS = {
    # vit-b
    'vitb_identity': {
        'ama_config': 'aicity_ego_vitb.yaml',
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/AMA/ckpt/old/vitb/best_performance.pth.tar',
    },
    'vitb_sppf': {
        'ama_config': 'aicity_ego_vitb_sppf.yaml',
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/AMA/ckpt/old/vitb_sppf/best_performance.pth.tar',
    },
    # vit-h
    'vith_identity': {
        'ama_config': 'aicity_ego_vith.yaml',
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/AMA/ckpt/old/vith/best_performance.pth.tar',
    },
    'vith_sppf': {
        'ama_config': 'aicity_ego_vith_sppf.yaml',
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/AMA/ckpt/old/vith_sppf/best_performance.pth.tar',
    },
    # vit-g
    'vitg_identity': {
        'ama_config': 'aicity_ego_vitg.yaml',
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/AMA/ckpt/old/vitg/best_performance.pth.tar',
    },
    'vitg_sppf': {
        'ama_config': 'aicity_ego_vitg_sppf.yaml',
        'ckpt': '/workspace/hailt/AI_Final_Project/AIcity2024-track3/AMA/ckpt/old/vitg_sppf/best_performance.pth.tar',
    },
}

_device = None
_feature_models_cache = {}
_ama_models_cache = {}


def get_device() -> torch.device:
    """Return CUDA device if available."""
    global _device
    if _device is None:
        _device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return _device


# ---------------------------------------------------------------------------
# Feature extraction (VideoMAE)
# ---------------------------------------------------------------------------

def _tensor_normalize(tensor: torch.Tensor, mean, std) -> torch.Tensor:
    if tensor.dtype == torch.uint8:
        tensor = tensor.float() / 255.0
    if isinstance(mean, list):
        mean = torch.tensor(mean)
    if isinstance(std, list):
        std = torch.tensor(std)
    return (tensor - mean) / std


def load_feature_model(feature_model: str = 'vitb') -> nn.Module:
    """
    Load finetuned VideoMAE model for feature extraction.

    Args:
        feature_model: 'vitb', 'vith', or 'vitg'
    """
    if feature_model not in FEATURE_MODELS:
        raise ValueError(f"Invalid feature_model: {feature_model}. "
                         f"Must be one of {list(FEATURE_MODELS.keys())}")

    if feature_model in _feature_models_cache:
        return _feature_models_cache[feature_model]

    cfg = FEATURE_MODELS[feature_model]
    device = get_device()

    # Match inference_video_feature_vitb.py loading logic
    if feature_model in ('vitb', 'vith'):
        model = cfg['builder'](num_classes=cfg['num_classes'])
        checkpoint = torch.load(cfg['ckpt'], map_location='cpu', weights_only=False)
        
        # Handle different checkpoint formats (match inference_video_feature_vitb.py lines 62-67)
        if 'model' in checkpoint:
            state = checkpoint['model']
        elif 'module' in checkpoint:
            state = checkpoint['module']
        else:
            state = checkpoint

        # Match inference_video_feature_vitg_original.py - simple load, no reset
        # Just load state_dict, keep head as-is from checkpoint (may be 16 classes if finetuned, or 710/174 if from K710/SSV2)
        fe_utils.load_state_dict(model, state, prefix='')
    else:
        # vit-g: we only need features, so just load checkpoint
        model = cfg['builder']()
        checkpoint = torch.load(cfg['ckpt'], map_location='cpu', weights_only=False)
        if 'model' in checkpoint:
            state = checkpoint['model']
        elif 'module' in checkpoint:
            state = checkpoint['module']
        else:
            state = checkpoint
        fe_utils.load_state_dict(model, state, prefix='')

    # Move to device AFTER loading
    model.to(device)
    model.eval()
    _feature_models_cache[feature_model] = model
    logger.info(f"Loaded {feature_model} feature extraction model")
    return model


def extract_features_for_video(
    video_path: str,
    feature_model: str,
    output_dir: str,
) -> Tuple[str, float, float]:
    """
    Extract VideoMAE features for a single video and save as .npz.

    Returns:
        (feature_path, fps, duration_seconds)
    """
    assert os.path.exists(video_path), f"Video not found: {video_path}"

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Create folder structure: extracted_features_web/{feature_model}/video_name/
    # This separates features by model size (vitb/vith/vitg) to avoid dimension mismatches
    model_feature_dir = os.path.join(output_dir, feature_model)
    os.makedirs(model_feature_dir, exist_ok=True)
    
    video_feature_dir = os.path.join(model_feature_dir, base_name)
    os.makedirs(video_feature_dir, exist_ok=True)
    
    # Save feature file: extracted_features_web/{feature_model}/video_name/video_name.npz
    feature_path = os.path.join(video_feature_dir, base_name + '.npz')

    device = get_device()
    model = load_feature_model(feature_model)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / max(fps, 1e-6)

    imgs_bs: List[np.ndarray] = []
    feat_arr = None
    a_arr = None

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    for i in range(frame_count):
        success, frame = cap.read()
        if not success:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgs_bs.append(img_rgb)

        if (i + 1) % 16 == 0 and i > 20:
            imgs_bs_torch = torch.as_tensor(np.stack(imgs_bs[::2]))  # 32 -> 16 frames

            frames = imgs_bs_torch  # T H W C
            frames = _tensor_normalize(frames, mean, std)

            # T H W C -> C T H W
            frames = frames.permute(3, 0, 1, 2)
            imgs_bs = imgs_bs[(len(imgs_bs) - 16):]

            with torch.no_grad():
                frames = torch.nn.functional.interpolate(
                    frames,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                )
                # frames is already a tensor [C, T, H, W], just add batch dimension
                video_input = frames.unsqueeze(0).to(device)

                feature, prediction = model(video_input)
                feature = feature.flatten()
                prediction = F.softmax(prediction, dim=1)

                feat = feature.detach().cpu().numpy()[None, ...]
                a_prob = prediction.detach().cpu().numpy()

                if feat_arr is None:
                    feat_arr = feat
                    a_arr = a_prob
                else:
                    feat_arr = np.concatenate((feat_arr, feat), axis=0)
                    a_arr = np.concatenate((a_arr, a_prob), axis=0)

    cap.release()

    if feat_arr is None or a_arr is None:
        raise RuntimeError(f"Video too short or failed to extract any chunks: {video_path}")

    logger.info(f"Feature extraction completed:")
    logger.info(f"  - Video: {video_path}")
    logger.info(f"  - FPS: {fps:.2f}, Duration: {duration:.2f}s, Frame count: {frame_count}")
    logger.info(f"  - Extracted features shape: {feat_arr.shape}")
    logger.info(f"  - Feature embedding dim: {feat_arr.shape[1]}")
    logger.info(f"  - Number of feature chunks: {feat_arr.shape[0]}")
    sys.stdout.flush()

    np.savez(feature_path, feats=feat_arr, a_prob=a_arr)
    logger.info(f"Saved features to: {feature_path}")
    
    # Auto-update configs in configs_test to point to extracted_features_web/
    # This allows eval.py to use the new features without manual config updates
    _update_configs_for_new_features(feature_model)
    
    return feature_path, float(fps), float(duration)


# ---------------------------------------------------------------------------
# Config auto-update for new features
# ---------------------------------------------------------------------------

def _update_configs_for_new_features(feature_model: str):
    """
    Auto-update configs in configs_test to point to extracted_features_web/{feature_model}/ folder.
    
    This ensures that when new features are extracted via web app, the configs in 
    configs_test are automatically updated to point to the correct model-specific folder.
    This prevents dimension mismatches (e.g., using vitg features with vitb model).
    
    Folder structure: extracted_features_web/{vitb|vith|vitg}/video_name/video_name.npz
    
    Note: This only updates the feat_folder path. For eval.py, you still need a JSON
    file with video_id format: "video_name/video_name" to match the folder structure.
    
    Args:
        feature_model: 'vitb', 'vith', or 'vitg' - determines which configs to update
    """
    configs_test_dir = os.path.join(BASE_DIR, '../AMA/configs_test')
    # Point to model-specific folder: extracted_features_web/vitb/ (or vith/vitg)
    extracted_features_dir = os.path.join(BASE_DIR, 'extracted_features_web', feature_model)
    
    if not os.path.exists(configs_test_dir):
        logger.warning(f"Configs test directory not found: {configs_test_dir}")
        return
    
    if not os.path.exists(extracted_features_dir):
        logger.warning(f"Extracted features directory not found: {extracted_features_dir}")
        return
    
    # Map feature_model to config file patterns
    # Config files in configs_test follow pattern: aicity_ego_vit{b|h|g}*.yaml
    config_patterns = {
        'vitb': ['*vitb*.yaml', 'aicity_ego_vitb*.yaml'],
        'vith': ['*vith*.yaml', 'aicity_ego_vith*.yaml'],
        'vitg': ['*vitg*.yaml', 'aicity_ego_vitg*.yaml'],
    }
    
    patterns = config_patterns.get(feature_model, ['*.yaml'])
    config_files = []
    for pattern in patterns:
        config_files.extend(glob.glob(os.path.join(configs_test_dir, pattern)))
    
    # Also get all yaml files if no specific pattern matches
    if not config_files:
        config_files = glob.glob(os.path.join(configs_test_dir, '*.yaml'))
    
    updated_count = 0
    for config_file in config_files:
        try:
            # Read config
            with open(config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # Update feat_folder to point to extracted_features_web/{feature_model}/
            if 'dataset' in config and isinstance(config['dataset'], dict):
                old_feat_folder = config['dataset'].get('feat_folder', '')
                # Only update if it's pointing to a different folder
                # This ensures each model uses its own feature folder
                if old_feat_folder != extracted_features_dir:
                    config['dataset']['feat_folder'] = extracted_features_dir
                    
                    # Write back
                    with open(config_file, 'w', encoding='utf-8') as f:
                        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
                    
                    logger.info(f"Updated config: {os.path.basename(config_file)} -> feat_folder: {extracted_features_dir}")
                    updated_count += 1
                else:
                    logger.debug(f"Config {os.path.basename(config_file)} already points to correct folder")
        except Exception as e:
            logger.warning(f"Failed to update config {config_file}: {e}")
    
    if updated_count > 0:
        logger.info(f"Auto-updated {updated_count} config(s) in configs_test for feature_model={feature_model}")
    else:
        logger.debug(f"No configs needed updating for feature_model={feature_model}")


# ---------------------------------------------------------------------------
# AMA inference
# ---------------------------------------------------------------------------

def load_ama_model(ama_model: str):
    """
    Load AMA model for action detection (backbone + neck).

    Args:
        ama_model: one of AMA_MODELS keys, e.g. 'vitb_identity', 'vitb_sppf', ...
    """
    if ama_model not in AMA_MODELS:
        raise ValueError(f"Invalid ama_model: {ama_model}. Must be one of {list(AMA_MODELS.keys())}")

    if ama_model in _ama_models_cache:
        return _ama_models_cache[ama_model]

    device = get_device()
    cfg_info = AMA_MODELS[ama_model]

    config_path = os.path.join(BASE_DIR, '../AMA/configs_test', cfg_info['ama_config'])

    # Some AMA backbones expect to open config files with a relative path like
    # 'configs/xlnet_config_512.json', assuming CWD == AMA root. We temporarily
    # switch CWD to the AMA folder while constructing the model to satisfy this.
    ama_root = os.path.join(BASE_DIR, '../AMA')
    old_cwd = os.getcwd()
    try:
        os.chdir(ama_root)
        cfg = load_config(config_path)
        model = make_meta_arch(cfg['model_name'], **cfg['model'])
    finally:
        os.chdir(old_cwd)

    # Match eval.py loading logic (lines 85, 97)
    # Wrap in DataParallel BEFORE loading checkpoint
    if device.type == 'cuda':
        # Parse device_ids from config (match eval.py main function lines 197-220)
        device_ids = []
        map_device = None
        config_devices = cfg.get('devices', ['cuda:0'])
        if config_devices:
            available_gpus = torch.cuda.device_count()
            for dev in config_devices:
                if isinstance(dev, str):
                    if dev.lower() == 'cpu':
                        map_device = 'cpu'
                        continue
                    if ':' in dev:
                        device_id = int(dev.split(':')[1])
                    elif dev.lower().startswith('cuda'):
                        device_id = 0
                    else:
                        device_id = int(dev)
                else:
                    device_id = int(dev)
                if device_id >= available_gpus:
                    logger.warning(f"Requested GPU {device_id} not available, using GPU 0")
                    device_id = 0
                device_ids.append(device_id)
            if map_device is None:
                map_device = device_ids[0] if device_ids else 'cpu'
        else:
            device_ids = [0]
            map_device = 0
        
        if device_ids:
            model = nn.DataParallel(model, device_ids=device_ids)
    else:
        map_device = 'cpu'
    
    model.to(device)

    ckpt_path = cfg_info.get('ckpt')

    if ckpt_path and os.path.exists(ckpt_path):
        logger.info(f"Loading AMA model '{ama_model}' from {ckpt_path}")
        # Match eval.py map_location logic (lines 234-240)
        if map_device == 'cpu':
            checkpoint = torch.load(ckpt_path, map_location='cpu')
        else:
            checkpoint = torch.load(
                ckpt_path,
                map_location=lambda storage, loc: storage.cuda(map_device)
            )
        logger.info(f"Checkpoint keys: {list(checkpoint.keys())}")
        sys.stdout.flush()
        
        # Load EMA model (match eval.py line 97/244)
        logger.info("Loading from EMA model ...")
        if 'state_dict_ema' in checkpoint:
            loaded_keys = model.load_state_dict(checkpoint['state_dict_ema'], strict=False)
            logger.info(f"Loaded from state_dict_ema. Missing keys: {len(loaded_keys.missing_keys)}, Unexpected keys: {len(loaded_keys.unexpected_keys)}")
            if len(loaded_keys.missing_keys) > 0:
                logger.warning(f"First 10 missing keys: {loaded_keys.missing_keys[:10]}")
            if len(loaded_keys.unexpected_keys) > 0:
                logger.warning(f"First 10 unexpected keys: {loaded_keys.unexpected_keys[:10]}")
        elif 'state_dict' in checkpoint:
            loaded_keys = model.load_state_dict(checkpoint['state_dict'], strict=False)
            logger.info(f"Loaded from state_dict. Missing keys: {len(loaded_keys.missing_keys)}, Unexpected keys: {len(loaded_keys.unexpected_keys)}")
            if len(loaded_keys.missing_keys) > 0:
                logger.warning(f"First 10 missing keys: {loaded_keys.missing_keys[:10]}")
            if len(loaded_keys.unexpected_keys) > 0:
                logger.warning(f"First 10 unexpected keys: {loaded_keys.unexpected_keys[:10]}")
        else:
            loaded_keys = model.load_state_dict(checkpoint, strict=False)
            logger.info(f"Loaded from root. Missing keys: {len(loaded_keys.missing_keys)}, Unexpected keys: {len(loaded_keys.unexpected_keys)}")
            if len(loaded_keys.missing_keys) > 0:
                logger.warning(f"First 10 missing keys: {loaded_keys.missing_keys[:10]}")
            if len(loaded_keys.unexpected_keys) > 0:
                logger.warning(f"First 10 unexpected keys: {loaded_keys.unexpected_keys[:10]}")
        sys.stdout.flush()
        del checkpoint
    else:
        logger.warning(f"AMA checkpoint not found for {ama_model} at {ckpt_path}, using untrained model")
        sys.stdout.flush()

    model.eval()

    _ama_models_cache[ama_model] = (model, cfg)
    return model, cfg


def run_ama_inference(
    feature_path: str,
    ama_model: str,
    fps: float = None,
    duration: float = None,
):
    """
    Run AMA inference on extracted features.
    
    This function loads a single feature file and runs inference. It does NOT require
    a JSON file - the feature_path is provided directly. This is used by the web app.
    
    For batch evaluation with eval.py, use the dataset loader which reads from JSON.

    Args:
        feature_path: Full path to .npz feature file (e.g., extracted_features_web/video_name/video_name.npz)
        ama_model: AMA model key (see AMA_MODELS)
        fps: Optional fps metadata (if None, uses default from config)
        duration: Optional duration in seconds (if None, estimates from feature chunks)
    
    Returns:
        List of detected action segments, each with keys: 't-start', 't-end', 'label', 'score'
    """
    device = get_device()
    model, cfg = load_ama_model(ama_model)

    data = np.load(feature_path)
    feats = data['feats'].astype(np.float32)  # [N_chunks, embed_dim]
    
    logger.info(f"Loading features from {feature_path}")
    logger.info(f"  - Features shape: {feats.shape}")
    logger.info(f"  - Expected input_dim from config: {cfg['dataset'].get('input_dim', 'N/A')}")
    if feats.shape[1] != cfg['dataset'].get('input_dim', feats.shape[1]):
        logger.warning(f"Feature dimension mismatch! Got {feats.shape[1]}, expected {cfg['dataset'].get('input_dim')}")
    sys.stdout.flush()

    default_fps = cfg['dataset'].get('default_fps', 30.0)
    fps = fps or default_fps
    if duration is None:
        feat_stride = cfg['dataset']['feat_stride']
        num_chunks = feats.shape[0]
        duration = (num_chunks * feat_stride) / max(fps, 1e-6)
        logger.info(f"Estimated duration from features: {duration:.2f}s (fps={fps:.1f}, chunks={num_chunks}, stride={feat_stride})")

    downsample_rate = cfg['dataset'].get('downsample_rate', 1)
    if downsample_rate > 1:
        logger.info(f"Downsampling features by factor {downsample_rate}")
    feats = feats[::downsample_rate, :]
    feat_stride = cfg['dataset']['feat_stride'] * downsample_rate

    feats = torch.from_numpy(np.ascontiguousarray(feats.transpose())).float()  # [C, T]
    logger.info(f"Final feature tensor shape: {feats.shape} (should be [C, T])")
    sys.stdout.flush()

    num_classes = cfg['dataset']['num_classes']
    seg_len = max(1, int(duration))
    segmentation_labels = torch.zeros((seg_len, num_classes), dtype=torch.float)

    # Extract video_id from feature_path
    # With new structure: extracted_features_web/video_name/video_name.npz
    # basename gives us "video_name.npz", then splitext gives "video_name"
    video_id = os.path.splitext(os.path.basename(feature_path))[0]
    video_item = {
        'video_id': video_id,
        'feats': feats,
        'segments': None,
        'labels': None,
        'fps': fps,
        'duration': duration,
        'feat_stride': feat_stride,
        'feat_num_frames': cfg['dataset']['num_frames'],
        'segmentation_labels': segmentation_labels,
    }

    video_list = [video_item]

    with torch.no_grad():
        output = model(video_list, is_training=False)

    results = []
    if len(output) > 0 and 'segments' in output[0] and output[0]['segments'].shape[0] > 0:
        segments = output[0]['segments']
        labels = output[0]['labels']
        scores = output[0]['scores']
        
        # Debug: print raw outputs
        logger.info(f"AMA inference output:")
        logger.info(f"  - Number of segments: {len(segments)}")
        logger.info(f"  - Segments shape: {segments.shape}")
        logger.info(f"  - Labels shape: {labels.shape}, unique labels: {torch.unique(labels).tolist()}")
        logger.info(f"  - Scores shape: {scores.shape}, min: {scores.min().item():.4f}, max: {scores.max().item():.4f}, mean: {scores.mean().item():.4f}")
        sys.stdout.flush()

        # Collect all segments with confidence > 50%
        CONFIDENCE_THRESHOLD = 0.5
        all_segments = []
        for i in range(len(segments)):
            score_val = float(scores[i].item())
            label_val = int(labels[i].item())
            # Only keep segments with confidence > 50%
            if score_val > CONFIDENCE_THRESHOLD:
                all_segments.append({
                    't-start': float(segments[i, 0].item()),
                    't-end': float(segments[i, 1].item()),
                    'label': label_val,
                    'score': score_val,
                    'index': i,
                })
        
        # Sort by score descending (keep all, no limit)
        all_segments.sort(key=lambda x: x['score'], reverse=True)
        
        logger.info(f"Detected {len(all_segments)} segments with confidence > {CONFIDENCE_THRESHOLD*100:.0f}%:")
        for idx, seg in enumerate(all_segments):
            logger.info(f"  [{idx+1}]: label={seg['label']}, score={seg['score']:.4f}, time=[{seg['t-start']:.2f}, {seg['t-end']:.2f}]")
            results.append({
                't-start': seg['t-start'],
                't-end': seg['t-end'],
                'label': seg['label'],
                'score': seg['score'],
            })
        sys.stdout.flush()
    else:
        logger.info(f"No segments found in output. Output keys: {output[0].keys() if len(output) > 0 else 'empty'}")
        sys.stdout.flush()

    return results


def run_full_pipeline(
    video_path: str,
    feature_model: str,
    ama_model: str,
    feature_output_dir: str,
):
    """
    Run full pipeline: video -> features -> AMA actions.
    
    This is the main function used by the web app. It:
    1. Extracts features from video using VideoMAE
    2. Saves features to: feature_output_dir/video_name/video_name.npz
    3. Runs AMA inference on the extracted features
    4. Returns detected actions
    
    Note: This does NOT require a JSON file. The feature_path is passed directly
    to run_ama_inference().

    Args:
        video_path: Path to input video file
        feature_model: Backbone model ('vitb', 'vith', 'vitg')
        ama_model: AMA model key (must match feature_model backbone)
        feature_output_dir: Directory to save extracted features
    
    Returns:
        Tuple of (action_segments, feature_path, fps, duration)
        - action_segments: List of detected actions with confidence > 50%
        - feature_path: Path to saved feature file
        - fps: Video FPS
        - duration: Video duration in seconds
    """
    # Sanity: enforce backbone consistency (vitb/vith/vitg)
    if not ama_model.startswith(feature_model):
        raise ValueError(
            f"Incompatible feature_model '{feature_model}' and ama_model '{ama_model}'. "
            "Backbone must match, e.g. vitb + vitb_identity/vitb_sppf."
        )

    feature_path, fps, duration = extract_features_for_video(
        video_path=video_path,
        feature_model=feature_model,
        output_dir=feature_output_dir,
    )

    actions = run_ama_inference(
        feature_path=feature_path,
        ama_model=ama_model,
        fps=fps,
        duration=duration,
    )

    return actions, feature_path, fps, duration
