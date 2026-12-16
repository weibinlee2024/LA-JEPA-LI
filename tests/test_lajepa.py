"""Correctness checks for the reproduction: indices, mask, flow, store, forward."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from eval.libero_plus_instructions import corrected_instruction, strip_perturbation_suffix
from lajepa.augment import ObservationAugmentor, _motion_blur
from lajepa.checkpoint import migrate_obs_modulation, remap_optimizer_state
from lajepa.data.dataset import _read_libero_window, crosses_joint_wrap, load_episode_arrays
from lajepa.data.normalize import fit_percentile
from lajepa.dropouts import camera_keep_mask
from lajepa.features.indices import action_valid, future_frame_indices, future_grid_valid, observation_frame_indices
from lajepa.features.store import FeatureStore
from lajepa.features.vjepa_encoder import VIT_L_PARAMS, VJEPAEncoder, apply_encoder_lora, count_parameters, prepare_vjepa_state
from lajepa.models.encoders import encode_instructions
from lajepa.flow_matching import interpolate, velocity_target
from lajepa.models.lajepa import LaJEPA
from lajepa.models.layers import bounded_squared_error, clip_token_norm, soft_clip
from lajepa.models.masking import attend, build_tripartite_mask
from lajepa.models.world_dit import WorldBlock
from lajepa.schedule import lora_lr_scale, policy_lr_scale


def _tiny_model(**kwargs) -> LaJEPA:
    cfg = dict(
        hidden_dim=32,
        depth=2,
        num_heads=4,
        feature_dim=16,
        text_dim=16,
        action_dim=4,
        proprio_dim=4,
        horizon=4,
        num_cameras=2,
        reduction="mean_pool",
        factors=[2, 2],
        predict_future=True,
    )
    cfg.update(kwargs)
    return LaJEPA(**cfg)


def _batch(model: LaJEPA, future_value: float = 0.0) -> dict:
    b, c, spatial, dim = 2, 2, 4, model.feat_norm.obs_mean.numel()
    return {
        "obs_features": torch.randn(b, c, 1, spatial, spatial, dim),
        "fut_features": torch.full((b, c, 2, spatial, spatial, dim), future_value),
        "fut_grid_mask": torch.ones(b, c, 2, dtype=torch.bool),
        "actions": torch.randn(b, model.horizon, model.action_dim),
        "action_mask": torch.ones(b, model.horizon, dtype=torch.bool),
        "proprio": torch.randn(b, 4),
        "text_embeds": torch.randn(b, 3, 16),
        "text_mask": torch.ones(b, 3, dtype=torch.bool),
    }


class IndexTests(unittest.TestCase):
    def test_tube_motion_is_16_frames_ending_at_t_plus_32(self):
        frames = future_frame_indices(10, "tube_motion")
        self.assertEqual(frames, list(range(12, 43, 2)))
        self.assertEqual(len(frames), 16)
        self.assertEqual(frames[-1] - 10, 32)
        self.assertEqual(len(frames) // 2, 8)

    def test_observation_tubelet_ends_at_t(self):
        self.assertEqual(observation_frame_indices(0), [0, 0])
        self.assertEqual(observation_frame_indices(5), [4, 5])

    def test_partial_future_grids_are_masked(self):
        valid = future_grid_valid(0, episode_length=6, encoding="tube_motion")
        # Frames 2 and 4 exist; 6 does not. Only the first grid (2, 4) is inside.
        self.assertEqual(valid, [True] + [False] * 7)


class MaskTests(unittest.TestCase):
    def test_block_pattern(self):
        mask = build_tripartite_mask(2, 3, 2)
        obs, fut, act = slice(0, 2), slice(2, 5), slice(5, 7)
        self.assertTrue(mask[obs, obs].all())
        self.assertFalse(mask[obs, fut].any())
        self.assertFalse(mask[obs, act].any())
        self.assertTrue(mask[fut, obs].all() and mask[fut, fut].all())
        self.assertFalse(mask[fut, act].any())
        self.assertTrue(mask[act, obs].all() and mask[act, act].all())
        self.assertFalse(mask[act, fut].any())

    def test_structured_attention_matches_the_dense_mask(self):
        torch.manual_seed(0)
        b, h, d = 2, 2, 8
        n_obs, n_fut, n_act = 3, 4, 2
        q = torch.randn(b, n_obs + n_fut + n_act, h, d)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        obs_keep = torch.tensor([[1, 1, 0], [1, 0, 1]], dtype=torch.bool)
        fut_keep = torch.ones(b, n_fut, dtype=torch.bool)
        act_keep = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
        dense = build_tripartite_mask(n_obs, n_fut, n_act, obs_keep, fut_keep, act_keep)
        scale = d ** -0.5
        logits = torch.einsum("bqhd,bkhd->bhqk", q, k) * scale
        logits = logits.masked_fill(~dense[:, None], float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        expected = torch.einsum("bhqk,bkhd->bqhd", weights, v)
        forbidden = weights.masked_select(~dense[:, None])
        self.assertEqual(float(forbidden.abs().max()), 0.0)
        got_obs = attend(q[:, :n_obs], k[:, :n_obs], v[:, :n_obs], obs_keep)
        self.assertTrue(torch.allclose(got_obs, expected[:, :n_obs], atol=1e-5))


class FlowTests(unittest.TestCase):
    def test_endpoints(self):
        data = torch.tensor([[2.0, -1.0]])
        noise = torch.tensor([[0.5, 0.25]])
        tau0 = torch.tensor([0.0])
        tau1 = torch.tensor([1.0])
        self.assertTrue(torch.allclose(interpolate(data, noise, tau0), noise))
        self.assertTrue(torch.allclose(interpolate(data, noise, tau1), data))
        self.assertTrue(torch.allclose(velocity_target(data, noise), data - noise))


class StoreTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FeatureStore.create(tmp, {"cameras": ["a"], "feature_dim": 4})
            obs = {"a": np.random.randn(3, 1, 2, 2, 4).astype(np.float16)}
            future = {"a": np.random.randn(3, 8, 2, 2, 4).astype(np.float16)}
            mask = np.ones((3, 8), dtype=np.uint8)
            mask[2, 4:] = 0
            store.add_episode("ep", obs, future, mask)
            store.save()
            again = FeatureStore.open(tmp)
            got = again.read_future("ep", "a", 1)
            self.assertEqual(got.shape, (8, 2, 2, 4))
            self.assertTrue(np.allclose(got, future["a"][1].astype(np.float32), atol=1e-3))
            self.assertEqual(again.read_future_mask("ep", 2).tolist(), mask[2].tolist())


class PolicyTests(unittest.TestCase):
    def test_action_forward_ignores_future_values(self):
        torch.manual_seed(0)
        model = _tiny_model()
        model.eval()
        batch = _batch(model, future_value=0.0)
        torch.manual_seed(1)
        first = model(batch)
        batch["fut_features"] = torch.randn_like(batch["fut_features"]) * 5
        torch.manual_seed(1)
        second = model(batch)
        self.assertTrue(torch.equal(first["action_loss"], second["action_loss"]))
        self.assertFalse(torch.allclose(first["future_loss"], second["future_loss"]))

    def test_backward_and_sample(self):
        torch.manual_seed(0)
        model = _tiny_model()
        batch = _batch(model)
        out = model(batch)
        out["loss"].backward()
        self.assertTrue(torch.isfinite(out["loss"]))
        model.eval()
        actions = model.sample_actions({key: value for key, value in batch.items() if key != "fut_features"}, steps=2)
        self.assertEqual(tuple(actions.shape), (2, model.horizon, model.action_dim))
        self.assertTrue(torch.isfinite(actions).all())

    def test_s_parameter_count_is_near_the_paper(self):
        model = LaJEPA(
            hidden_dim=384,
            depth=12,
            num_heads=6,
            feature_dim=1024,
            text_dim=1024,
            action_dim=7,
            proprio_dim=8,
            num_cameras=2,
            reduction="mean_pool",
            factors=[2, 2],
        )
        count = model.trainable_count()
        self.assertGreater(count, 90_000_000)
        self.assertLess(count, 100_000_000)
        robotwin = LaJEPA(
            hidden_dim=384,
            depth=12,
            num_heads=6,
            feature_dim=1024,
            text_dim=1024,
            action_dim=14,
            proprio_dim=14,
            num_cameras=3,
            reduction="patch_group",
            factors=[2, 4, 4],
        )
        self.assertGreater(robotwin.trainable_count() - count, 10_000_000)


class DeadlockRegressionTests(unittest.TestCase):
    def test_residual_branches_are_not_zero_initialized(self):
        model = _tiny_model()
        for block in (model.world.blocks[0], model.action.blocks[0]):
            self.assertGreater(int(torch.count_nonzero(block.attn.out_proj.weight)), 0)
            self.assertGreater(int(torch.count_nonzero(block.mlp.down.weight)), 0)
            self.assertEqual(int(torch.count_nonzero(block.ada.proj.weight)), 0)

    def test_adaln_and_residual_branches_receive_gradients(self):
        torch.manual_seed(0)
        model = _tiny_model()
        batch = _batch(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        blocks = (model.world.blocks[0], model.action.blocks[0])

        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            model(batch)["loss"].backward()
            if step == 1:
                for block in blocks:
                    self.assertGreater(float(block.ada.proj.weight.grad.abs().sum()), 0.0)
            if step == 2:
                for block in blocks:
                    self.assertGreater(float(block.ada.proj.weight.grad.abs().sum()), 0.0)
                    self.assertGreater(float(block.attn.out_proj.weight.grad.abs().sum()), 0.0)
                    self.assertGreater(float(block.mlp.down.weight.grad.abs().sum()), 0.0)
            optimizer.step()

        for block in blocks:
            self.assertGreater(int(torch.count_nonzero(block.ada.proj.weight)), 0)
            self.assertGreater(int(torch.count_nonzero(block.attn.out_proj.weight)), 0)
            self.assertGreater(int(torch.count_nonzero(block.mlp.down.weight)), 0)

    def test_observation_features_affect_actions_after_update(self):
        torch.manual_seed(0)
        model = _tiny_model()
        batch = _batch(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            model(batch)["loss"].backward()
            optimizer.step()
        model.eval()

        actions = {key: value for key, value in batch.items() if key not in ("fut_features", "fut_grid_mask")}
        first = model.sample_actions(actions, steps=2, generator=torch.Generator().manual_seed(3))
        changed = dict(actions)
        changed["obs_features"] = torch.randn_like(actions["obs_features"]) * 5.0
        second = model.sample_actions(changed, steps=2, generator=torch.Generator().manual_seed(3))
        self.assertGreater(float((first - second).abs().max()), 0.0)


class ObservationModulationTests(unittest.TestCase):
    """The observation stream must not be reachable by the future loss.

    Sharing one AdaLN between the constant-timestep observation stream and the
    tau_f future stream let the future branch grow the tau-dependent subspace of
    the shared weight: on the 30k joint checkpoint the future scale reached 105
    while the observation scale stayed at 0.71. ``obs_mod`` replaces the
    observation stream's ``ada(world.time(0))`` product, which is constant.
    """

    def test_obs_mod_reproduces_the_pre_decoupling_product(self):
        torch.manual_seed(0)
        model = _tiny_model()
        # A trained checkpoint has a non-zero AdaLN, which is what makes the
        # derived value meaningful.
        with torch.no_grad():
            for block in model.world.blocks:
                block.ada.proj.weight.normal_(0.0, 0.05)
                block.ada.proj.bias.normal_(0.0, 0.05)
        state = {key: value.clone() for key, value in model.state_dict().items()}
        for key in [name for name in state if name.endswith(".obs_mod")]:
            del state[key]
        derived = migrate_obs_modulation(state, model)
        self.assertEqual(len(derived), len(model.world.blocks))
        with torch.no_grad():
            t0 = model.world.time(torch.zeros(1))
            for index, block in enumerate(model.world.blocks):
                expected = torch.cat([chunk.squeeze(0) for chunk in block.ada(t0)], dim=0).view(6, -1)
                self.assertTrue(torch.allclose(state[f"world.blocks.{index}.obs_mod"], expected, atol=1e-6))
                self.assertGreater(int(torch.count_nonzero(state[f"world.blocks.{index}.obs_mod"])), 0)

    def test_migration_leaves_a_fresh_checkpoint_alone(self):
        model = _tiny_model()
        state = dict(model.state_dict())
        self.assertEqual(migrate_obs_modulation(state, model), [])

    def _warm_up(self, model, batch, steps: int = 3):
        """AdaLN-zero starts every block as the identity, so the modulation only
        receives a gradient once the residual branches are non-zero."""
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            model(batch)["loss"].backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def test_action_loss_does_not_reach_the_time_embedder(self):
        torch.manual_seed(0)
        # The returned action_loss and future_loss are detached, so the weights
        # isolate one branch of the total loss.
        model = _tiny_model(future_loss_weight=0.0)
        batch = _batch(model)
        self._warm_up(model, batch)
        model(batch)["loss"].backward()
        # The observation stream reads obs_mod, so the action path no longer
        # touches the shared time embedder at all.
        grad = model.world.time.mlp[0].weight.grad
        self.assertTrue(grad is None or float(grad.abs().sum()) == 0.0)
        self.assertIsNotNone(model.world.blocks[0].obs_mod.grad)
        self.assertGreater(float(model.world.blocks[0].obs_mod.grad.abs().sum()), 0.0)

    def test_future_loss_still_trains_the_future_modulation(self):
        torch.manual_seed(0)
        model = _tiny_model(action_loss_weight=0.0)
        batch = _batch(model)
        self._warm_up(model, batch)
        model(batch)["loss"].backward()
        self.assertGreater(float(model.world.time.mlp[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.world.blocks[0].ada.proj.weight.grad.abs().sum()), 0.0)

    def test_tau_ctx_no_longer_changes_the_cached_observation(self):
        torch.manual_seed(0)
        model = _tiny_model()
        model.eval()
        batch = _batch(model)
        actions = {key: value for key, value in batch.items() if key not in ("fut_features", "fut_grid_mask")}
        seed = torch.Generator().manual_seed(5)
        first = model.sample_actions(actions, steps=2, tau_ctx=0.0, generator=seed)
        seed = torch.Generator().manual_seed(5)
        second = model.sample_actions(actions, steps=2, tau_ctx=0.7, generator=seed)
        self.assertTrue(torch.equal(first, second))

    def test_soft_clip_bounds_without_distorting_small_values(self):
        value = torch.tensor([0.0, 1.0, 2.0, 3.4, 200.0])
        clipped = soft_clip(value, 8.0)
        self.assertEqual(float(clipped[0]), 0.0)
        self.assertLess(float(clipped[1]), 1.0)
        self.assertGreater(float(clipped[1]), 0.99)
        self.assertGreater(float(clipped[3]), 3.2)
        self.assertLess(float(clipped[3]), 3.5)
        self.assertLessEqual(float(clipped[4]), 8.0)

    def test_modulation_bound_caps_a_grown_adaln(self):
        torch.manual_seed(0)
        model = _tiny_model(world_modulation_bound=8.0)
        with torch.no_grad():
            for block in model.world.blocks:
                block.ada.proj.weight.normal_(0.0, 5.0)
                block.ada.proj.bias.normal_(0.0, 5.0)
        # Read the modulation the future stream actually uses, after the bound.
        seen: list[float] = []

        def hook(_module, _inputs, output):
            for chunk in output:
                seen.append(float(chunk.detach().abs().max()))

        handles = [block.ada.register_forward_hook(hook) for block in model.world.blocks]
        # Also record what modulate receives, which is the bounded value.
        bounded: list[float] = []

        def modulate_hook(_module, _inputs, output):
            bounded.append(float(output.detach().abs().max()))

        handles += [block.norm1.register_forward_hook(modulate_hook) for block in model.world.blocks]
        out = model(_batch(model))
        for handle in handles:
            handle.remove()
        self.assertTrue(torch.isfinite(out["loss"]))
        # The raw AdaLN output is far outside the bound ...
        self.assertGreater(max(seen), 8.0)
        # ... but the modulated activations handed to the attention projections
        # are capped, which is what breaks the amplification loop.
        self.assertGreater(len(bounded), 0)
        self.assertLessEqual(max(bounded), 8.0 * 6.0)

    def test_bounded_squared_error_keeps_a_gradient_above_the_threshold(self):
        pred = torch.tensor([0.0, 0.0], requires_grad=True)
        target = torch.tensor([1.0, 50.0])
        error = bounded_squared_error(pred, target, 4.0)
        error.sum().backward()
        self.assertAlmostEqual(float(error[0]), 1.0, places=5)
        self.assertGreater(float(error[1]), 4.0)
        # clamp_max would have produced 0.0 here and killed the update. The plain
        # squared error would give -100.0; the capped value is 2*sqrt(max_error).
        self.assertAlmostEqual(float(pred.grad[0]), -2.0, places=5)
        self.assertAlmostEqual(float(pred.grad[1]), -4.0, places=5)

    def test_bounded_squared_error_stays_finite_on_an_exact_match(self):
        # ``torch.where`` backpropagates through the branch it did not select,
        # so a ``sqrt``-based tail turned every exactly-solved element into a
        # NaN gradient (``0 * inf``). Under bf16 such elements are common, and a
        # single NaN makes the whole optimizer step non-finite.
        for dtype in (torch.float32, torch.bfloat16):
            pred = torch.zeros(4, dtype=dtype, requires_grad=True)
            target = torch.zeros(4, dtype=dtype)
            loss = bounded_squared_error(pred, target, 25.0).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all(), dtype)
            self.assertEqual(float(loss), 0.0)
            # A zero residual has zero gradient, not NaN.
            self.assertTrue((pred.grad == 0).all(), dtype)

    def test_bounded_squared_error_tail_matches_the_closed_form(self):
        limit = 4.0
        pred = torch.tensor([2.0, 10.0, 0.0, -7.0], requires_grad=True)
        target = torch.tensor([0.0, 0.0, 5.0, 0.0])
        error = bounded_squared_error(pred, target, limit)
        # Residual 2 is exactly at the threshold and stays quadratic; the other
        # three exceed it and take the linear tail.
        expected = [4.0, 2.0 * 2.0 * 10.0 - 4.0, 2.0 * 2.0 * 5.0 - 4.0, 2.0 * 2.0 * 7.0 - 4.0]
        for got, want in zip(error.tolist(), expected):
            self.assertAlmostEqual(got, want, places=5)
        # Above the threshold the slope is capped at 2 * sqrt(limit).
        error.sum().backward()
        self.assertAlmostEqual(float(pred.grad[0]), 4.0, places=5)
        self.assertAlmostEqual(float(pred.grad[1]), 4.0, places=5)
        self.assertAlmostEqual(float(pred.grad[2]), -4.0, places=5)
        self.assertAlmostEqual(float(pred.grad[3]), -4.0, places=5)

    def test_resume_derives_obs_mod_and_refuses_a_stale_optimizer(self):
        from omegaconf import OmegaConf

        from lajepa.ema import ModelEMA
        from lajepa.train import _resume, _save

        torch.manual_seed(0)
        model = _tiny_model()
        batch = _batch(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        ema = ModelEMA(model, decay=0.9)
        # Train briefly so the AdaLN is non-zero, which is what makes a derived
        # obs_mod meaningful.
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            model(batch)["loss"].backward()
            optimizer.step()
            ema.update(model)
        cfg = OmegaConf.create({"resume": None, "load_optimizer": True})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            _save(path, model, ema, optimizer, 3, None, cfg)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            # Strip everything the pre-decoupling format would not have had.
            for key in [name for name in payload["model"] if name.endswith(".obs_mod")]:
                del payload["model"][key]
                payload["ema"].pop(key, None)
            payload.pop("optimizer_param_names")
            torch.save(payload, path)

            fresh = _tiny_model()
            fresh_ema = ModelEMA(fresh, decay=0.9)
            fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
            cfg = OmegaConf.create({"resume": str(path), "load_optimizer": True})
            step = _resume(cfg, fresh, fresh_ema, fresh_optimizer, torch.device("cpu"))

        self.assertEqual(step, 4)
        for index, block in enumerate(fresh.world.blocks):
            self.assertGreater(int(torch.count_nonzero(block.obs_mod)), 0)
            shadow = fresh_ema.shadow[f"world.blocks.{index}.obs_mod"]
            self.assertGreater(int(torch.count_nonzero(shadow)), 0)
        # The saved optimizer state is keyed by flat index and cannot be mapped
        # onto an order that now contains obs_mod, so it must not be loaded.
        self.assertEqual(len(fresh_optimizer.state), 0)

    def test_optimizer_state_remaps_by_name(self):
        saved = {
            "state": {0: {"step": 1}, 1: {"step": 2}, 2: {"step": 3}},
            "param_groups": [{"params": [0, 1]}, {"params": [2]}],
        }
        remapped = remap_optimizer_state(saved, ["a", "b", "c"], ["c", "a", "b"])
        self.assertEqual(remapped["param_groups"][0]["params"], [1, 2])
        self.assertEqual(remapped["param_groups"][1]["params"], [0])
        # Saved index 0 was "a", which now sits at flat index 1.
        self.assertEqual(remapped["state"][1]["step"], 1)
        self.assertEqual(remapped["state"][2]["step"], 2)
        self.assertEqual(remapped["state"][0]["step"], 3)
        with self.assertRaises(ValueError):
            remap_optimizer_state(saved, ["a", "b", "c"], ["a", "b"])


class WorldStreamPathTests(unittest.TestCase):
    """The two paths that no longer receive an observation timestep embedding."""

    def test_world_only_forward_and_backward(self):
        torch.manual_seed(0)
        model = _tiny_model(world_only=True, world_modulation_bound=8.0)
        batch = _batch(model)
        out = model(batch)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(float(out["action_loss"]), 0.0)
        self.assertGreater(float(out["future_loss"]), 0.0)
        out["loss"].backward()
        named = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
        for name, grad in named.items():
            self.assertTrue(torch.isfinite(grad).all(), name)
        # world_only skips the Action DiT entirely.
        self.assertFalse(any(name.startswith("action.") for name in named))
        # obs_mod starts at zero, and so do the gates of both streams, so the
        # first backward cannot reach the observation trunk at all: every
        # gradient inside attend_future is zero until ada.proj leaves zero.
        # That is pre-existing zero-init behaviour, not a deadlock -- ada.proj
        # is trained through the MLP shift/scale, which is not gated. Training
        # must open the path and start moving obs_mod.
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch)["loss"]
            loss.backward()
            optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        obs_grad = model.world.blocks[0].obs_mod.grad
        self.assertIsNotNone(obs_grad)
        self.assertTrue(torch.isfinite(obs_grad).all())
        self.assertGreater(int(torch.count_nonzero(obs_grad)), 0)
        self.assertGreater(int(torch.count_nonzero(model.world.blocks[0].obs_mod)), 0)

    def test_predict_future_false_needs_no_timestep(self):
        # With predict_future off, t_fut is None and WorldBlock must not call
        # ada at all; a regression here raises instead of training.
        torch.manual_seed(0)
        model = _tiny_model(predict_future=False, world_modulation_bound=8.0)
        batch = _batch(model)
        out = model(batch)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(float(out["future_loss"]), 0.0)
        self.assertGreater(float(out["action_loss"]), 0.0)
        out["loss"].backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)


class EncoderTests(unittest.TestCase):
    def test_vit_l_parameter_count(self):
        encoder = VJEPAEncoder.vit_l()
        self.assertEqual(count_parameters(encoder), VIT_L_PARAMS)

    def test_tiny_forward_and_lora(self):
        encoder = VJEPAEncoder.tiny()
        images = torch.rand(2, 3, 2, 32, 32)
        features = encoder(images)
        self.assertEqual(tuple(features.shape), (2, 1, 2, 2, 32))
        apply_encoder_lora(encoder, last_n_blocks=1, rank=4, alpha=8, dropout=0.0)
        trainable = [name for name, param in encoder.named_parameters() if param.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all("lora_" in name for name in trainable))
        loss = encoder(images).square().mean()
        loss.backward()

    def test_distilled_checkpoint_names_map_onto_the_encoder(self):
        weight = torch.arange(4, dtype=torch.float32)
        payload = {
            "encoder": {"module.backbone.blocks.0.norm1.weight": torch.zeros(4)},
            "ema_encoder": {
                "module.backbone.blocks.0.norm1.weight": weight,
                "module.backbone.patch_embed_img.proj.weight": torch.ones(2, 3, 1, 2, 2),
                "module.backbone.img_mod_embed": torch.ones(1, 1, 4),
                "module.backbone.video_mod_embed": torch.zeros(1, 1, 4),
            },
        }
        state, source = prepare_vjepa_state(payload)
        self.assertEqual(source, "ema_encoder")
        self.assertTrue(torch.equal(state["blocks.0.norm1.weight"], weight))
        self.assertEqual(tuple(state["image_patch_embed.proj.weight"].shape), (2, 3, 1, 2, 2))
        self.assertEqual(tuple(state["modality_embed"].shape), (2, 4))
        self.assertEqual(float(state["modality_embed"][1].sum()), 0.0)

    def test_instruction_strings_become_flan_tokens(self):
        class _Encoder:
            output_dim = 4

            def __call__(self, texts):
                hidden = torch.zeros(len(texts), 3, 4)
                hidden[:, :, 0] = torch.arange(len(texts)).float()[:, None]
                mask = torch.tensor([[True, True, False]] * len(texts))
                return hidden, mask

        cached = torch.ones(1, 2, 4)
        batch = {"text_embeds": cached, "instruction": ["ignored"]}
        self.assertIs(encode_instructions(batch, _Encoder())["text_embeds"], cached)
        fresh = encode_instructions({"instruction": ["pick the bowl", "open the drawer"]}, _Encoder())
        self.assertEqual(tuple(fresh["text_embeds"].shape), (2, 3, 4))
        self.assertEqual(tuple(fresh["text_mask"].shape), (2, 3))
        self.assertEqual(float(fresh["text_embeds"][1, 0, 0]), 1.0)


class AugmentDropoutNormTests(unittest.TestCase):
    def test_bypass_keeps_observations(self):
        aug = ObservationAugmentor(bypass_prob=1.0)
        images = torch.rand(2, 2, 3, 16, 16)
        self.assertTrue(torch.equal(aug(images), images))

    def test_motion_blur_keeps_spatial_size(self):
        frames = torch.rand(2, 3, 32, 32)
        for length in (6, 7, 20):
            output = _motion_blur(frames, length, 0.4)
            self.assertEqual(tuple(output.shape), tuple(frames.shape))

    def test_photometric_augment_runs(self):
        aug = ObservationAugmentor(bypass_prob=0.0, photometric_prob=1.0, corruption_prob=0.0, rotation_prob=0.0)
        images = torch.rand(2, 2, 3, 16, 16)
        output = aug(images)
        self.assertEqual(tuple(output.shape), tuple(images.shape))
        self.assertTrue(torch.isfinite(output).all())

    def test_camera_dropout_keeps_one_view(self):
        torch.manual_seed(0)
        keep = camera_keep_mask(2000, 2, prob=1.0, eligible=[0, 1])
        self.assertTrue(keep.any(dim=1).all())
        self.assertEqual(int(keep.sum()), 2000)

    def test_percentile_endpoints_and_gripper(self):
        values = np.linspace(0, 1, 100, dtype=np.float32)[:, None]
        values = np.concatenate([values, values], axis=1)
        normalizer = fit_percentile(values, gripper_indices=[1])
        low = np.percentile(values[:, 0], 1)
        high = np.percentile(values[:, 0], 99)
        mapped = normalizer.normalize(np.array([low, 0.0], dtype=np.float32))
        self.assertAlmostEqual(float(mapped[0]), -1.0, places=5)
        self.assertAlmostEqual(float(mapped[1]), -1.0, places=5)
        restored = normalizer.unnormalize(mapped)
        self.assertAlmostEqual(float(restored[1]), 0.0, places=5)

    def test_libero_hdf5_flip_and_proprio(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pick_the_bowl_demo.hdf5"
            with h5py.File(path, "w") as handle:
                group = handle.create_group("data/demo_0")
                rgb = np.zeros((2, 4, 4, 3), dtype=np.uint8)
                rgb[:, 0, 0, 0] = 255
                group.create_dataset("actions", data=np.ones((2, 7), dtype=np.float64))
                obs = group.create_group("obs")
                obs.create_dataset("agentview_rgb", data=rgb)
                obs.create_dataset("eye_in_hand_rgb", data=rgb + 1)
                obs.create_dataset("ee_pos", data=np.full((2, 3), 0.1))
                obs.create_dataset("ee_ori", data=np.full((2, 3), 0.2))
                obs.create_dataset("gripper_states", data=np.full((2, 2), 0.3))
            arrays = load_episode_arrays(Path(directory), {"path": str(path), "demo": "demo_0"})
        self.assertEqual(arrays["images"].shape, (2, 2, 4, 4, 3))
        self.assertEqual(int(arrays["images"][0, 0, -1, -1, 0]), 255)
        self.assertEqual(arrays["states"].shape, (2, 8))
        self.assertEqual(arrays["actions"].shape, (2, 7))

    def test_lazy_hdf5_matches_full_window(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pick_the_bowl_demo.hdf5"
            frames = 4
            with h5py.File(path, "w") as handle:
                group = handle.create_group("data/demo_0")
                group.create_dataset("actions", data=np.arange(frames * 7, dtype=np.float64).reshape(frames, 7))
                obs = group.create_group("obs")
                for camera, offset in (("agentview_rgb", 10), ("eye_in_hand_rgb", 40)):
                    image = np.zeros((frames, 4, 4, 3), dtype=np.uint8)
                    for index in range(frames):
                        image[index, 0, 0, 0] = offset + index
                    obs.create_dataset(camera, data=image)
                obs.create_dataset("ee_pos", data=np.arange(frames * 3, dtype=np.float64).reshape(frames, 3))
                obs.create_dataset("ee_ori", data=np.arange(frames * 3, dtype=np.float64).reshape(frames, 3) + 100)
                obs.create_dataset("gripper_states", data=np.arange(frames * 2, dtype=np.float64).reshape(frames, 2) + 200)
            episode = {"path": str(path), "demo": "demo_0", "num_frames": frames}
            full = load_episode_arrays(Path(directory), episode)
            for t in (0, 2, 3):
                obs_idx = observation_frame_indices(t)
                valid = action_valid(t, frames, 4)
                lazy_obs, lazy_action, lazy_state, num_cameras = _read_libero_window(
                    path,
                    "demo_0",
                    obs_idx,
                    t,
                    horizon=4,
                    valid_actions=valid,
                    image_size=4,
                    cameras=["agentview", "wrist"],
                )
                expected_obs = np.stack([full["images"][index] for index in obs_idx], axis=1)
                self.assertTrue(np.array_equal(lazy_obs, expected_obs))
                expected_action = np.zeros((4, 7), dtype=np.float32)
                for step, (index, keep) in enumerate(zip(range(t, t + 4), valid)):
                    if keep:
                        expected_action[step] = full["actions"][index]
                self.assertTrue(np.array_equal(lazy_action, expected_action))
                self.assertTrue(np.array_equal(lazy_state, full["states"][t]))
                self.assertEqual(num_cameras, 2)

    def test_joint_wrap(self):
        smooth = np.linspace(-1, 1, 20)[:, None]
        jump = smooth.copy()
        jump[10, 0] = jump[9, 0] + 4
        self.assertFalse(crosses_joint_wrap(smooth))
        self.assertTrue(crosses_joint_wrap(jump))

    def test_instruction_suffixes_from_the_paper(self):
        soup = "pick up the alphabet soup and place it in the basket view 0 0 100 2 4 initstate 0"
        bowl = "pick up the black bowl between the plate and the ramekin and place it on the plate light 1"
        self.assertEqual(strip_perturbation_suffix(soup), "pick up the alphabet soup and place it in the basket")
        self.assertEqual(strip_perturbation_suffix(bowl), "pick up the black bowl between the plate and the ramekin and place it on the plate")
        paraphrase = "Pick the akita black bowl between the plate and the ramekin and place it on the plate"
        self.assertEqual(corrected_instruction(paraphrase, category="language", base_instruction="other"), paraphrase)

    def test_observation_keys_ignore_future_time(self):
        torch.manual_seed(0)
        hidden, heads = 32, 4
        block = WorldBlock(hidden, heads, 2.0)
        with torch.no_grad():
            block.ada.proj.weight.normal_()
            block.ada.proj.bias.normal_()
        obs = torch.randn(2, 4, hidden)
        fut = torch.randn(2, 3, hidden)
        cond = torch.randn(2, 2, hidden)
        keep = torch.ones(2, 4, dtype=torch.bool)
        fut_keep = torch.ones(2, 3, dtype=torch.bool)
        cond_keep = torch.ones(2, 2, dtype=torch.bool)
        head_dim = hidden // heads
        obs_cos = torch.randn(4, head_dim)
        obs_sin = torch.randn(4, head_dim)
        fut_cos = torch.randn(3, head_dim)
        fut_sin = torch.randn(3, head_dim)
        t_obs = torch.randn(2, hidden)
        t_a = torch.randn(2, hidden)
        t_b = torch.randn(2, hidden)
        _, _, k_a, v_a = block(
            obs, fut, cond, cond_keep, t_obs, obs_cos, obs_sin, fut_cos, fut_sin, keep, fut_keep, t_a
        )
        _, _, k_b, v_b = block(
            obs, fut, cond, cond_keep, t_obs, obs_cos, obs_sin, fut_cos, fut_sin, keep, fut_keep, t_b
        )
        self.assertTrue(torch.equal(k_a, k_b))
        self.assertTrue(torch.equal(v_a, v_b))

    def test_schedule_tail(self):
        total = 1000
        self.assertAlmostEqual(policy_lr_scale(total - 1, total), 0.01)
        self.assertAlmostEqual(lora_lr_scale(total - 1, total), 0.01)
        self.assertGreater(policy_lr_scale(0, total), 0.0)


def _modulated_models(**kwargs):
    """An uncapped and a capped tiny model with identical weights.

    At initialisation every AdaLN and FinalHead projection is zero, so the
    timestep embedding cannot change the output at all and the future loss is
    MSE(0, target) whatever it is. Perturbing those projections makes the
    embedding observable, which is what the cap acts on.
    """
    torch.manual_seed(0)
    plain = _tiny_model()
    torch.manual_seed(0)
    capped = _tiny_model(**kwargs)
    for model in (plain, capped):
        torch.manual_seed(123)
        for block in model.world.blocks:
            torch.nn.init.normal_(block.ada.proj.weight, std=0.05)
            torch.nn.init.normal_(block.ada.proj.bias, std=0.05)
        for head in model.world.out_proj.values():
            torch.nn.init.normal_(head.modulation.weight, std=0.05)
            torch.nn.init.normal_(head.proj.weight, std=0.05)
    return plain, capped


class TimeEmbeddingBoundTests(unittest.TestCase):
    """The timestep-embedding cap must be exactly the identity below the cap.

    The cap exists because the World DiT's timestep embedding is the one knob
    that scales every block's AdaLN at once: on the failed joint run its norm
    went 8.4 -> 1.9 over 25k steps and then jumped to 40 in under 900 steps,
    taking the raw AdaLN output from 19 to 144, while its weight Frobenius norm
    moved 3% so weight decay could not restrain it. Resuming a checkpoint whose
    embedding is already under the cap must therefore change nothing.
    """

    def test_identity_below_bound(self):
        torch.manual_seed(0)
        x = torch.randn(4, 7, 16) * 0.3
        self.assertTrue(torch.equal(clip_token_norm(x, 100.0), x))
        self.assertTrue(torch.equal(clip_token_norm(x, None), x))

    def test_caps_above_bound(self):
        torch.manual_seed(0)
        x = torch.randn(4, 7, 16)
        x = x / x.norm(dim=-1, keepdim=True) * 10.0
        out = clip_token_norm(x, 2.0)
        self.assertAlmostEqual(float(out.norm(dim=-1).max()), 2.0, places=4)
        self.assertTrue(torch.allclose(out, x * 0.2, atol=1e-5))

    def test_gradient_flows_only_above_bound(self):
        x = torch.zeros(1, 1, 4, requires_grad=True)
        with torch.no_grad():
            x[0, 0, 0] = 1.0
        clip_token_norm(x, 10.0).sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))

    def test_model_forward_unchanged_when_embedding_is_under_cap(self):
        plain, capped = _modulated_models(world_time_norm_bound=1.0e6)
        for (name, left), (_, right) in zip(plain.named_parameters(), capped.named_parameters()):
            self.assertTrue(torch.equal(left, right), name)
        batch = _batch(plain, future_value=0.25)
        torch.manual_seed(7)
        out_plain = plain(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        torch.manual_seed(7)
        out_capped = capped(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        self.assertTrue(torch.equal(out_plain["loss"], out_capped["loss"]))
        self.assertTrue(torch.equal(out_plain["future_loss"], out_capped["future_loss"]))

    def test_model_forward_changes_when_cap_bites(self):
        plain, capped = _modulated_models(world_time_norm_bound=1.0e-3)
        batch = _batch(plain, future_value=0.25)
        torch.manual_seed(7)
        out_plain = plain(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        torch.manual_seed(7)
        out_capped = capped(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        self.assertFalse(torch.equal(out_plain["future_loss"], out_capped["future_loss"]))


class StreamNormCapTests(unittest.TestCase):
    """The residual-stream ceiling bounds both streams and is the identity below it.

    Measured per sublayer on the failed joint run, the future residual stream grew
    from 80 to 1129 through the gated attention (54%) and gated MLP (46%) terms;
    the ungated cross-attention contributed 0.4%. Nothing downstream can see that
    scale: every sublayer reads through an affine-free LayerNorm and FinalHead
    normalises its input, so the ceiling costs nothing below it.
    """

    def _stream_norms(self, model, batch, tau):
        captured: dict[str, float] = {}

        def hook(_module, _inputs, output):
            captured["fut"] = float(output[1].detach().float().norm(dim=-1).max())
            captured["obs"] = float(output[0].detach().float().norm(dim=-1).max())

        handle = model.world.blocks[-1].register_forward_hook(hook)
        try:
            model(batch, tau_f=tau, tau_a=tau)
        finally:
            handle.remove()
        return captured

    def test_cap_bounds_both_streams(self):
        torch.manual_seed(0)
        model = _tiny_model(world_stream_norm_cap=1.0)
        batch = _batch(model, future_value=0.25)
        norms = self._stream_norms(model, batch, torch.tensor([0.3, 0.8]))
        self.assertLessEqual(norms["fut"], 1.0 + 1e-4)
        self.assertLessEqual(norms["obs"], 1.0 + 1e-4)

    def test_uncapped_stream_exceeds_the_cap(self):
        torch.manual_seed(0)
        model = _tiny_model()
        batch = _batch(model, future_value=0.25)
        norms = self._stream_norms(model, batch, torch.tensor([0.3, 0.8]))
        self.assertGreater(norms["fut"], 1.0)

    def test_cap_is_identity_when_stream_is_below_it(self):
        plain, capped = _modulated_models(world_stream_norm_cap=1.0e6)
        for (name, left), (_, right) in zip(plain.named_parameters(), capped.named_parameters()):
            self.assertTrue(torch.equal(left, right), name)
        batch = _batch(plain, future_value=0.25)
        torch.manual_seed(7)
        out_plain = plain(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        torch.manual_seed(7)
        out_capped = capped(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        self.assertTrue(torch.equal(out_plain["loss"], out_capped["loss"]))
        self.assertTrue(torch.equal(out_plain["future_loss"], out_capped["future_loss"]))

    def test_cap_changes_the_forward_when_it_bites(self):
        plain, capped = _modulated_models(world_stream_norm_cap=1.0e-3)
        batch = _batch(plain, future_value=0.25)
        torch.manual_seed(7)
        out_plain = plain(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        torch.manual_seed(7)
        out_capped = capped(batch, tau_f=torch.tensor([0.3, 0.8]), tau_a=torch.tensor([0.2, 0.6]))
        self.assertFalse(torch.equal(out_plain["future_loss"], out_capped["future_loss"]))


if __name__ == "__main__":
    unittest.main()
