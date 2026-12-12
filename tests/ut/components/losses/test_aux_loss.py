# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Auxiliary gradients must follow the scalar objective under recomputation."""

import inspect
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_parallel.components import functional, losses
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.components.losses.aux_loss import (
    aux_loss_auto_scale,
    aux_loss_scale_context,
    bind_aux_loss_scale,
    global_load_balancing_loss,
    load_balancing_loss,
    sequence_load_balancing_loss,
    set_aux_loss_scale,
)
from tests.common.mark_utils import arg_mark


class TestSequenceLoadBalancingLoss(unittest.TestCase):
    """Keep sequence statistics compatible with Tensor factory signatures."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_sequence_factory_call_matches_dtensor_signature(self) -> None:
        """Feature: Sequence loss Tensor factory compatibility.
        Description: Bind the actual factory call to the HP DTensor signature, using CPU math.
        Expectation: The call accepts one shape argument without needing a process group.
        """
        original_new_zeros = torch.Tensor.new_zeros
        factory_signature = inspect.signature(DTensor.new_zeros)
        shapes = []

        def _checked_new_zeros(tensor, *args, **kwargs):
            """Check the real DTensor signature without simulating distributed execution."""
            factory_signature.bind(tensor, *args, **kwargs)
            shapes.append(args[0])
            return original_new_zeros(tensor, *args, **kwargs)

        scores = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        with patch.object(torch.Tensor, "new_zeros", new=_checked_new_zeros):
            actual = sequence_load_balancing_loss(scores, torch.tensor([[0], [1]]), torch.tensor([0, 1]), 2)
        self.assertIn((2, 2), shapes)
        torch.testing.assert_close(actual, torch.tensor(1.8))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_sequence_loss_and_gradients_match_dense_reference(self) -> None:
        """Feature: Per-sequence MoE load balancing.
        Description: Accumulate expert probabilities with unmasked, masked and empty inputs.
        Expectation: The loss and score gradients match a per-sequence dense reference on CPU.
        """
        values = torch.tensor([[4., 2., 1.], [2., 3., 1.], [1., 1., 4.], [1., 2., 3.]])
        experts = torch.tensor([[0, 1], [0, 1], [0, 2], [1, 2]])
        sequence_ids = torch.tensor([0, 1, 1, 2])
        for token_count, mask in (
                (4, None), (4, torch.tensor([True, True, False, False])),
                (4, torch.zeros(4, dtype=torch.bool)), (0, None)):
            with self.subTest(tokens=token_count, mask=mask):
                scores = values[:token_count].clone().requires_grad_()
                selected = experts[:token_count]
                ids = sequence_ids[:token_count]
                actual = sequence_load_balancing_loss(scores, selected, ids, 3, mask)
                reference_terms = []
                for sequence in range(3):
                    valid = ids == sequence
                    if mask is not None:
                        valid = valid & mask
                    if not valid.any():
                        continue
                    probabilities = scores[valid] / scores[valid].sum(-1, keepdim=True)
                    counts = torch.bincount(selected[valid].flatten(), minlength=3).float()
                    reference_terms.append(3 * ((counts / counts.sum()) * probabilities.mean(0)).sum())
                expected = torch.stack(reference_terms).mean() if reference_terms else scores.sum() * 0
                torch.testing.assert_close(actual, expected)
                actual_gradient = torch.autograd.grad(actual, scores, retain_graph=True)[0]
                torch.testing.assert_close(actual_gradient, torch.autograd.grad(expected, scores)[0])
                self.assertEqual(actual.device.type, "cpu")


class TestLoadBalancingAndGlobalLoss(unittest.TestCase):
    """Verify micro-batch Switch aux_loss, linear partial decomposition, and global_aux_loss."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_load_balancing_loss_matches_switch_reference(self) -> None:
        """Feature: Per-layer micro-batch Switch aux_loss.
        Description: Compare unmasked, masked, all-masked and empty inputs against the Switch formula.
        Expectation: Loss values and score gradients match the reference across all cases.
        """
        values = torch.tensor([[4., 2., 1.], [2., 3., 1.], [1., 1., 4.], [1., 2., 3.]])
        experts = torch.tensor([[0, 1], [0, 1], [0, 2], [1, 2]])
        for token_count, mask in (
                (4, None),
                (4, torch.tensor([True, True, False, True])),
                (4, torch.zeros(4, dtype=torch.bool)),
                (0, None)):
            with self.subTest(tokens=token_count, mask=mask):
                scores = values[:token_count].clone().requires_grad_()
                selected = experts[:token_count]
                actual = load_balancing_loss(scores, selected, mask)
                valid = torch.ones(token_count, dtype=torch.bool) if mask is None else mask
                if valid.any():
                    probs = scores[valid] / scores[valid].sum(-1, keepdim=True)
                    counts = torch.bincount(selected[valid].flatten(), minlength=3).float()
                    expected = 3.0 * ((counts / counts.sum()) * probs.mean(0)).sum()
                else:
                    expected = scores.sum() * 0
                torch.testing.assert_close(actual, expected)
                actual_grad = torch.autograd.grad(actual, scores, retain_graph=True)[0]
                expected_grad = torch.autograd.grad(expected, scores)[0]
                torch.testing.assert_close(actual_grad, expected_grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_local_partial_decomposition_sums_to_global_without_backward_comm(self) -> None:
        """Feature: Zero-backward-comm linear decomposition for aux_loss and seq_aux_loss.
        Description: Split tokens into two shards, sum counts via mocked all_reduce, and keep local probs.
        Expectation: Partial losses and gradients sum to the full-batch reference without differentiable all-reduce.
        """
        full_scores = torch.tensor([[4., 2., 1.], [2., 3., 1.], [1., 1., 4.], [1., 2., 3.]], requires_grad=True)
        selected = torch.tensor([[0, 1], [0, 1], [0, 2], [1, 2]])
        seq_ids = torch.tensor([0, 0, 1, 1])
        mask = torch.tensor([True, False, True, True])
        expected_aux = load_balancing_loss(full_scores, selected, mask)
        expected_aux_grad = torch.autograd.grad(expected_aux, full_scores, retain_graph=True)[0]
        expected_seq = sequence_load_balancing_loss(full_scores, selected, seq_ids, 2, mask)
        expected_seq_grad = torch.autograd.grad(expected_seq, full_scores)[0]

        shards = (slice(0, 2), slice(2, 4))
        global_aux_counts = torch.tensor([2., 2., 2.])
        global_seq_counts = torch.tensor([[1., 1., 0.], [1., 1., 2.]])
        aux_partials, aux_grads = [], []
        seq_partials, seq_grads = [], []
        with patch("hyper_parallel.components.losses.aux_loss.differentiable_all_reduce") as diff_reduce:
            for shard in shards:
                s_aux = full_scores.detach()[shard].clone().requires_grad_()
                with patch(
                    "hyper_parallel.components.losses.aux_loss.dist.all_reduce",
                    side_effect=lambda tensor, group=None: tensor.copy_(global_aux_counts),
                ):
                    p_aux = load_balancing_loss(
                        s_aux, selected[shard], mask[shard], ("g",), return_local_partial=True,
                    )
                aux_partials.append(p_aux)
                aux_grads.append(torch.autograd.grad(p_aux, s_aux)[0])

                s_seq = full_scores.detach()[shard].clone().requires_grad_()
                with patch(
                    "hyper_parallel.components.losses.aux_loss.dist.all_reduce",
                    side_effect=lambda tensor, group=None: tensor.copy_(global_seq_counts),
                ):
                    p_seq = sequence_load_balancing_loss(
                        s_seq, selected[shard], seq_ids[shard], 2, mask[shard], ("g",),
                        return_local_partial=True,
                    )
                seq_partials.append(p_seq)
                seq_grads.append(torch.autograd.grad(p_seq, s_seq)[0])
            diff_reduce.assert_not_called()

        torch.testing.assert_close(aux_partials[0] + aux_partials[1], expected_aux)
        torch.testing.assert_close(torch.cat(aux_grads, dim=0), expected_aux_grad)
        torch.testing.assert_close(seq_partials[0] + seq_partials[1], expected_seq)
        torch.testing.assert_close(torch.cat(seq_grads, dim=0), expected_seq_grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_global_load_balancing_loss_matches_qwen3_reference(self) -> None:
        """Feature: Qwen3 global-batch load-balancing loss.
        Description: Compare global_load_balancing_loss against E * sum(f_global * P_micro) with masks and empty inputs.
        Expectation: Values and gradients match the reference formula across masked, unmasked and empty inputs.
        """
        values = torch.tensor([[3., 1., 2., 4.], [1., 4., 2., 1.], [2., 2., 3., 1.]])
        avg_counts = torch.tensor([5., 2., 3., 2.])
        for token_count, mask, counts in (
                (3, None, avg_counts),
                (3, torch.tensor([True, False, True]), avg_counts),
                (3, torch.zeros(3, dtype=torch.bool), torch.zeros(4)),
                (0, None, torch.zeros(4))):
            with self.subTest(tokens=token_count, mask=mask):
                scores = values[:token_count].clone().requires_grad_()
                valid_count = int(mask.sum().item()) if mask is not None else token_count
                actual = global_load_balancing_loss(scores, counts, valid_count, mask)
                if valid_count > 0 and counts.sum() > 0:
                    valid = torch.ones(token_count, dtype=torch.bool) if mask is None else mask
                    probs = scores[valid] / scores[valid].sum(-1, keepdim=True)
                    expected = 4.0 * ((counts / counts.sum()) * probs.mean(0)).sum()
                else:
                    expected = scores.sum() * 0
                torch.testing.assert_close(actual, expected)
                actual_grad = torch.autograd.grad(actual, scores, retain_graph=True)[0]
                expected_grad = torch.autograd.grad(expected, scores)[0]
                torch.testing.assert_close(actual_grad, expected_grad)


class TestAuxLossScale(unittest.TestCase):
    """Compare injected gradients against an explicit scalar objective."""

    def setUp(self) -> None:
        """Keep CPU checkpoint tests independent of the registered accelerator."""
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")

    def tearDown(self) -> None:
        """Restore the standalone API's default scale."""
        set_aux_loss_scale(torch.tensor(1.0))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_scaling_exports_belong_to_losses(self) -> None:
        """Feature: Auxiliary-loss exports.
        Description: Resolve the public scaler and microstep context from the losses package.
        Expectation: Each export retains its implementation and is absent from functional.
        """
        for function in (
            aux_loss_auto_scale,
            aux_loss_scale_context,
            bind_aux_loss_scale,
            global_load_balancing_loss,
            load_balancing_loss,
            sequence_load_balancing_loss,
            set_aux_loss_scale,
        ):
            with self.subTest(name=function.__name__):
                self.assertIs(getattr(losses, function.__name__), function)
                self.assertFalse(hasattr(functional, function.__name__))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_scale_reduce_groups_caches_once_per_microstep(self) -> None:
        """Feature: Cached scalar backward scale reduction.
        Description: Attach three layers sharing the same scale_reduce_groups inside one aux_loss_scale_context.
        Expectation: dist.all_reduce runs exactly once in backward and all layers receive the reduced multiplier.
        """
        x = torch.tensor([2.0, 3.0], requires_grad=True)
        group = object()
        with patch(
            "hyper_parallel.components.losses.aux_loss.dist.all_reduce",
            side_effect=lambda tensor, group=None: tensor.mul_(4.0),
        ) as mock_reduce:
            with aux_loss_scale_context():
                out = x * 1.0
                for coeff in (0.1, 0.2, 0.3):
                    out = aux_loss_auto_scale(out, coeff * x.square().sum(), scale_reduce_groups=(group,))
                loss = out.sum() * 0
                bind_aux_loss_scale(loss)
                (loss * 0.5).backward()
        mock_reduce.assert_called_once()
        # Reduced scale = 0.5 * 4 = 2.0; sum of coeffs = 0.6; d/dx(x^2) = 2x -> 2.0 * 0.6 * 2x = 2.4x.
        torch.testing.assert_close(x.grad, 2.4 * x.detach())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_weighting_and_checkpoint_match_explicit_loss(self) -> None:
        """
        Feature: Auxiliary-loss training lifecycle.
        Description: Token weighting, loss scaling and checkpointing affect both losses.
        Expectation: Eager and both checkpoint modes match the explicitly weighted auxiliary gradient.
        """
        for use_checkpoint in (False, True):
            for reentrant in (False, True):
                for scale in (0.0, 0.125, 3.0):
                    with self.subTest(checkpoint=use_checkpoint, reentrant=reentrant, scale=scale):
                        value = torch.tensor([0.5, 2.0], requires_grad=True)

                        def forward(inputs: torch.Tensor) -> torch.Tensor:
                            """Attach a scalar penalty to an unchanged activation."""
                            return aux_loss_auto_scale(inputs.square(), inputs.pow(3).mean())

                        with aux_loss_scale_context():
                            output = (
                                checkpoint(forward, value, use_reentrant=reentrant)
                                if use_checkpoint else forward(value)
                            )
                            loss = output.sum()
                            bind_aux_loss_scale(loss)
                            (loss * scale).backward()
                        expected = scale * (2 * value.detach() + 1.5 * value.detach().square())
                        torch.testing.assert_close(value.grad, expected)
                        torch.testing.assert_close(output, value.detach().square())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_contexts_and_manual_scale_do_not_leak(self) -> None:
        """
        Feature: Auxiliary-loss training lifecycle.
        Description: Nested microsteps restore their context and preserve manual callers.
        Expectation: Nested contexts remain independent and the manual fallback retains its own scale.
        """
        set_aux_loss_scale(torch.tensor(7.0))
        outer = torch.tensor(2.0, requires_grad=True)
        inner = torch.tensor(3.0, requires_grad=True)
        with aux_loss_scale_context():
            outer_loss = aux_loss_auto_scale(outer * 0, outer.square())
            bind_aux_loss_scale(outer_loss)
            with aux_loss_scale_context():
                inner_loss = aux_loss_auto_scale(inner * 0, inner.square())
                bind_aux_loss_scale(inner_loss)
                (inner_loss * 0.5).backward()
            (outer_loss * 0.25).backward()
        torch.testing.assert_close(outer.grad, torch.tensor(1.0))
        torch.testing.assert_close(inner.grad, torch.tensor(3.0))
        standalone = torch.tensor(2.0, requires_grad=True)
        aux_loss_auto_scale(standalone * 0, standalone.square()).backward()
        torch.testing.assert_close(standalone.grad, torch.tensor(28.0))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_no_auxiliary_loss_leaves_main_gradient_unchanged(self) -> None:
        """
        Feature: Auxiliary-loss training lifecycle.
        Description: Ordinary models retain the same scalar objective.
        Expectation: The main gradient remains exactly that of the task loss.
        """
        value = torch.tensor(2.0, requires_grad=True)
        with aux_loss_scale_context():
            loss = value.square()
            bind_aux_loss_scale(loss)
            (loss * 0.25).backward()
        torch.testing.assert_close(value.grad, torch.tensor(1.0))
