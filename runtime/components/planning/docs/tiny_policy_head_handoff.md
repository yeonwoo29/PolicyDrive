# Tiny Cross-Attention Policy Head Handoff

## Current Status

The Tiny cross-attention policy head implementation has been reverted for now.

The codebase is back to the original motion/planning behavior:

- no `TinyCrossAttentionPolicyHead` class
- no `policy_logits` / `policy_cmd` in `planning_output`
- no `planning_loss_policy_cmd`
- no policy command accuracy summary in `tools/test.py`
- no `Policy Command Head` latency item in `tools/benchmark.py`
- no policy head config options in `planning_small_stage2.py`

This file remains as a design note so the next Codex can re-implement the idea cleanly when needed.

## Intended Goal

Predict the ego coarse path command:

```text
0 = turn_right
1 = turn_left
2 = go_straight
```

The target label is the existing `gt_ego_fut_cmd` one-hot tensor.

## Proposed Design

Use a tiny cross-attention policy head after the existing motion/planning interaction stack.

The existing stack already updates sparse scene tokens with temporal, agent, ego, and map context:

```text
temp_gnn -> gnn -> cross_gnn -> ffn
```

The policy head should reuse those updated sparse tokens instead of adding another heavy full-scene GNN.

Recommended graph/message-passing view:

```text
Q  = 3 learnable command queries: [right, left, straight]
KV = selected agent/object tokens + selected map tokens

command/policy nodes <- agent/object nodes
command/policy nodes <- map nodes
```

Recommended small context:

```text
policy_num_det = 32
policy_num_map = 10
num command queries = 3
```

So the core attention is roughly:

```text
Q = 3
K = 42
```

This should be much cheaper than running self-attention over all scene tokens.

## Recommended Implementation Points

If re-implementing later, touch these files:

```text
projects/mmdet3d_plugin/models/motion/motion_planning_head_v13.py
projects/configs/planning_configs/planning_small_stage2.py
tools/test.py
tools/benchmark.py
```

In `motion_planning_head_v13.py`, place the policy head after the interact loop has produced the final `instance_feature` and `anchor_embed`, and after ego has been appended:

```text
instance_feature = [agent_1, ..., agent_N, ego]
anchor_embed     = [agent_anchor_1, ..., agent_anchor_N, ego_anchor]
```

Use:

```text
ego_feature = instance_feature[:, num_anchor:]
agent_context = top-k instance_feature[:, :num_anchor]
map_context = top-k map_instance_feature
```

Output:

```text
policy_logits: [B, 3]
policy_cmd: argmax(policy_logits)
```

Training loss:

```text
CrossEntropyLoss(policy_logits, gt_ego_fut_cmd.argmax(-1))
```

Evaluation:

- overall accuracy
- balanced accuracy
- per-class accuracy
- confusion matrix with rows=target and cols=prediction

## Important Caveat

The existing checkpoint:

```text
ckpts/planning_nusc_stage2.pth
```

does not contain weights for a future policy head. If the head is re-added, immediate inference with this checkpoint will leave the new head randomly initialized unless it is trained or finetuned.

Meaningful command accuracy requires finetuning/training the new head.

## Environment Notes From Previous Attempt

Full inference was not completed in the Windows PowerShell environment used previously:

- default `python` lacked `mmcv`
- one command path lacked `torch`
- conda env `torch118_win` had `torch 2.5.1+cu118` and CUDA, but lacked `mmcv`
- WSL `/usr/bin/python3` existed but lacked `torch` and `mmcv`
- `data/nuscenes` looked unusable from that shell

The project likely needs to be run from the correct training/inference environment where `torch`, `mmcv`, `mmdet`, `mmdet3d`, `diffusers`, custom ops, and nuScenes data are available.

## Suggested Future Workflow

1. Re-add the tiny policy head.
2. Load the stage2 checkpoint with missing-key tolerance.
3. Finetune with the new policy loss.
4. Watch:

```text
planning_loss_policy_cmd
planning_policy_cmd_acc
```

5. Run inference and calculate command accuracy.
6. Run benchmark and report policy head latency separately.
7. Only after command accuracy is stable, try replacing oracle command selection with predicted command selection.

Keep the planner's oracle command path unchanged during initial training:

```text
policy_use_predicted_cmd = False
```

After the head is trained, test command-free planning separately:

```text
policy_use_predicted_cmd = True
```
