import pytest
import torch

from smhc import calculate_hair_metrics


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')


@pytest.mark.parametrize('count', [5, 35])
def test_batched_metrics_against_all_pairs(count):
    # Partial warps, non-unit and zero tangents, and a second threshold batch.
    rng = torch.Generator().manual_seed(137)
    gt = torch.rand(131, 3, generator=rng)
    recon = torch.rand(65, 3, generator=rng)
    gt_dir = torch.randn(131, 3, generator=rng)
    recon_dir = torch.randn(65, 3, generator=rng)
    gt_dir[::13] = 0
    recon_dir[::11] = 0
    radii = torch.rand(count, generator=rng) * 0.5
    angles = torch.rand(count, generator=rng) * 180

    args = radii, angles, gt, gt_dir, recon, recon_dir
    actual = calculate_hair_metrics(*args, dir_signed=None)

    distance = (gt[:, None] - recon).norm(dim=-1)
    denom = gt_dir.norm(dim=-1)[:, None] * recon_dir.norm(dim=-1)
    cosine = (gt_dir @ recon_dir.T / denom).clamp(-1, 1)
    angle = torch.stack((cosine.abs(), cosine)).acos().rad2deg()
    hits = (
        (denom > 0)
        & (distance <= radii[:, None, None])
        & (angle[:, None] <= angles[:, None, None])
    )
    precision = hits.any(dim=2).float().mean(dim=2) * 100
    recall = hits.any(dim=3).float().mean(dim=2) * 100
    total = precision + recall
    fscore = torch.where(total > 0, 2 * precision * recall / total, 0.)
    torch.testing.assert_close(actual, (precision, recall, fscore))
    for mode, signed in enumerate((False, True)):
        single = calculate_hair_metrics(*args, dir_signed=signed)
        torch.testing.assert_close(single, tuple(scores[mode] for scores in actual))


@pytest.mark.parametrize('dir_signed', [False, True])
def test_independent_threshold_matches(dir_signed):
    # Only the far point matches the signed direction. The close point must
    # not contribute its distance to the far point's direction test.
    gt = torch.tensor([[0., 0., 0.]])
    gt_dir = torch.tensor([[1., 0., 0.]])
    recon = torch.tensor([[0.25, 0., 0.], [1., 0., 0.]])
    recon_dir = torch.tensor([[-1., 0., 0.], [1., 0., 0.]])
    radii = torch.tensor([1., 0.5, 0.1, 1.])
    angles = torch.tensor([5., 5., 180., 5.])
    precision, recall, fscore = calculate_hair_metrics(
        radii, angles, gt, gt_dir, recon, recon_dir, dir_signed
    )
    expected_p = [50., 0., 0., 50.] if dir_signed else [100., 50., 0., 100.]
    expected_r = [100., 0., 0., 100.] if dir_signed else [100., 100., 0., 100.]
    torch.testing.assert_close(precision, torch.tensor(expected_p))
    torch.testing.assert_close(recall, torch.tensor(expected_r))
    assert fscore[2] == 0


def test_angle_thresholds_for_opposite_directions():
    point = torch.zeros(1, 3)
    tangent = torch.tensor([[1., 0., 0.]])
    angles = torch.tensor([0., 90., 180., 360.])
    result = calculate_hair_metrics(
        torch.ones_like(angles), angles, point, tangent, point, -tangent, dir_signed=None
    )
    expected = torch.tensor([[100., 100., 100., 100.], [0., 0., 100., 100.]])
    torch.testing.assert_close(result, (expected, expected, expected))
