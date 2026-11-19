"""Global seen-class score calibration; never accepts a sample's true split."""
import numpy as np


SCORE_TYPE = 'sum_of_crop_and_disease_log_softmax'


def add_candidate_bias(scores, candidate_ids, biased_ids, bias):
    values = np.asarray(scores, dtype=np.float64)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    chosen = list(biased_ids)
    if values.ndim != 2 or values.shape[1] != len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError('Invalid score matrix or candidate catalogue')
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(ids.tolist()):
        raise ValueError('Invalid explicit bias target catalogue')
    if not np.isfinite(values).all() or not np.isfinite(bias) or bias < 0:
        raise ValueError('Scores and nonnegative bias must be finite')
    return values + float(bias) * np.isin(ids, chosen)[None, :]


def validate_calibration_artifact(artifact, checkpoint):
    if artifact.get('schema_version') != 1 or artifact.get('score_type') != SCORE_TYPE:
        raise ValueError('Unsupported calibration format or score definition')
    if artifact.get('selection_source') != 'training_only_proxy':
        raise ValueError('Runtime calibration requires a training-only proxy artifact')
    gamma = artifact.get('gamma')
    if not isinstance(gamma, (int, float)) or not np.isfinite(gamma) or gamma < 0:
        raise ValueError('Invalid gamma')
    if artifact['backbone_model_name'] != checkpoint['config']['backbone']['model_name']:
        raise ValueError('Calibration backbone does not match checkpoint')
    if artifact['official_train_sha256'] != checkpoint['data_provenance']['train']['sha256']:
        raise ValueError('Calibration training source differs from checkpoint')
    if artifact.get('target_checkpoint_sha256') and artifact['target_checkpoint_sha256'] != checkpoint.get('_checkpoint_sha256'):
        raise ValueError('Calibration was fitted for a different target model checkpoint')
    candidates = [r['composition_id'] for r in checkpoint['vocabulary']['candidates']]
    seen = artifact['seen_composition_ids']
    if not seen or len(set(seen)) != len(seen) or not set(seen) < set(candidates):
        raise ValueError('Invalid seen candidate catalogue')
    return artifact


def calibrate_tensor(scores, candidate_ids, artifact):
    import torch
    candidates = torch.as_tensor(candidate_ids, device=scores.device, dtype=torch.long)
    if scores.ndim != 2 or scores.shape[1] != len(candidates):
        raise ValueError('Scores must have one column per candidate')
    seen = torch.tensor(artifact['seen_composition_ids'], device=scores.device, dtype=torch.long)
    mask = torch.isin(candidates, seen)
    # Match the diagnostic's float64 arithmetic and fixed catalogue tie rule.
    return scores.double() - float(artifact['gamma']) * mask[None, :]


def calibrate_scores(scores, candidate_ids, seen_ids, gamma):
    values = np.asarray(scores, dtype=np.float64)
    candidates = np.asarray(candidate_ids, dtype=np.int64)
    if values.ndim != 2 or candidates.ndim != 1 or values.shape[1] != len(candidates):
        raise ValueError('Scores must have one column per candidate')
    if len(set(candidates.tolist())) != len(candidates):
        raise ValueError('Duplicate candidate IDs')
    if not np.isfinite(values).all() or not np.isfinite(gamma) or gamma < 0:
        raise ValueError('Scores must be finite; gamma must be finite and nonnegative')
    seen = np.isin(candidates, list(seen_ids))
    return values - float(gamma) * seen[None, :]


def classification_metrics(scores, candidate_ids, targets):
    candidates = np.asarray(candidate_ids, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    # Fixed tie rule: candidate catalogue order. No truth-dependent tie breaks.
    ranking = np.argsort(-scores, axis=1, kind='stable')[:, :min(5, len(candidates))]
    predicted = candidates[ranking]
    return {'images': len(targets), 'top1': float(np.mean(predicted[:, 0] == targets)),
            'top5': float(np.mean(np.any(predicted == targets[:, None], axis=1)))}


def harmonic_mean(seen, unseen):
    return 2*seen*unseen/(seen+unseen) if seen+unseen else 0.
