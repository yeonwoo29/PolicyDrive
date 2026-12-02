PATH_LABELS = [
    "keep",
    "turn_left",
    "turn_right",
    "lane_change_left",
    "lane_change_right",
]

SPEED_LABELS = [
    "maintain",
    "slow_down",
    "speed_up",
    "stop",
    "creep",
]

CAUSE_LABELS = [
    "none",
    "lead",
    "crossing_conflict",
    "merge_conflict",
    "stopline_rule",
]

FINAL_BEHAVIOR_LABELS = [
    "go_straight",
    "turn_left",
    "turn_right",
    "lane_change_left",
    "lane_change_right",
    "keep_follow",
    "yield",
    "stop",
    "stop_creep",
]

FINAL_BEHAVIOR_PRIORITY = [
    "yield",
    "keep_follow",
    "stop_creep",
    "stop",
    "turn_left",
    "turn_right",
    "lane_change_left",
    "lane_change_right",
    "go_straight",
]

COARSE_COMMAND_LABELS = [
    "turn_right",
    "turn_left",
    "go_straight",
]

CAMERA_ORDER = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
]

CONVERTER_CAMERA_ORDER = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
