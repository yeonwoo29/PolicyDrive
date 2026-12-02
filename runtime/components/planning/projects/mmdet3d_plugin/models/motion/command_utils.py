import os

import torch


_OVERRIDE_KEY = "_planning_command_override"
_RANDOM_GENERATOR = torch.Generator(device="cpu")
_RANDOM_GENERATOR_SEED = None
_COMMAND_NAMES = ("right", "left", "straight")
_LOG_FILE = None
_LOG_PATH = None
_LOG_SAMPLE_INDEX = 0


def _command_mode():
    mode = os.environ.get("PLANNING_COMMAND_MODE", "predicted").strip().lower()
    aliases = {
        "gt": "baseline",
        "nusc": "baseline",
        "ncap": "baseline",
        "forward": "straight",
        "go_straight": "straight",
        "left_turn": "left",
        "right_turn": "right",
        "pred": "predicted",
        "prediction": "predicted",
        "policy": "predicted",
    }
    return aliases.get(mode, mode)


def get_command_mode():
    return _command_mode()


def is_forced_command_mode():
    return _command_mode() in {"baseline", "right", "left", "straight", "random"}


def _random_command(bs, device):
    global _RANDOM_GENERATOR_SEED
    seed = int(os.environ.get("PLANNING_COMMAND_SEED", "0"))
    if _RANDOM_GENERATOR_SEED != seed:
        _RANDOM_GENERATOR.manual_seed(seed)
        _RANDOM_GENERATOR_SEED = seed
    return torch.randint(
        0,
        len(_COMMAND_NAMES),
        (bs,),
        generator=_RANDOM_GENERATOR,
        dtype=torch.long,
    ).to(device)


def _get_log_file():
    global _LOG_FILE, _LOG_PATH
    log_path = os.environ.get("PLANNING_COMMAND_LOG", "").strip()
    if not log_path:
        return None
    if _LOG_FILE is not None and _LOG_PATH == log_path:
        return _LOG_FILE
    if _LOG_FILE is not None:
        _LOG_FILE.close()
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    _LOG_FILE = open(log_path, "w", encoding="utf-8")
    _LOG_PATH = log_path
    _LOG_FILE.write("sample_index,mode,command,command_name\n")
    _LOG_FILE.flush()
    return _LOG_FILE


def _log_commands(mode, cmd):
    global _LOG_SAMPLE_INDEX
    log_file = _get_log_file()
    if log_file is None:
        return
    cmd_cpu = cmd.detach().cpu().long().tolist()
    for command in cmd_cpu:
        name = _COMMAND_NAMES[command] if 0 <= command < len(_COMMAND_NAMES) else "unknown"
        log_file.write(f"{_LOG_SAMPLE_INDEX},{mode},{command},{name}\n")
        _LOG_SAMPLE_INDEX += 1
    log_file.flush()


def one_hot_command(cmd, reference, num_cmd=3):
    prob = reference.new_zeros(cmd.shape[0], num_cmd)
    prob.scatter_(1, cmd.to(prob.device).long().view(-1, 1), 1)
    return prob


def resolve_planning_command(data, device, bs, mutate=False):
    if _OVERRIDE_KEY in data:
        return data[_OVERRIDE_KEY].to(device=device, dtype=torch.long)

    gt_cmd = data["gt_ego_fut_cmd"].argmax(dim=-1).to(device=device, dtype=torch.long)
    mode = _command_mode()
    if mode in ("baseline", "predicted"):
        cmd = gt_cmd
    elif mode == "right":
        cmd = torch.full((bs,), 0, dtype=torch.long, device=device)
    elif mode == "left":
        cmd = torch.full((bs,), 1, dtype=torch.long, device=device)
    elif mode == "straight":
        cmd = torch.full((bs,), 2, dtype=torch.long, device=device)
    elif mode == "random":
        cmd = _random_command(bs, device)
    else:
        valid = "baseline, predicted, right, left, straight, random"
        raise ValueError(f"Unknown PLANNING_COMMAND_MODE={mode!r}; valid: {valid}")

    if mutate:
        data[_OVERRIDE_KEY] = cmd.detach()
        one_hot = torch.zeros_like(data["gt_ego_fut_cmd"])
        one_hot.scatter_(1, cmd.to(one_hot.device).view(-1, 1), 1)
        data["gt_ego_fut_cmd"] = one_hot
        _log_commands(mode, cmd)
    return cmd
