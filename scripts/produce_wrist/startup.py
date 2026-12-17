"""Only the initial, passive CAN snapshot before offering M."""


def initial_feedback(read, interface):
    for attempt in range(3):
        try:
            return read(interface)
        except TimeoutError as exc:
            if attempt == 2:
                raise TimeoutError(
                    f"右从臂 {interface} 连续 3 次未收到完整 CAN 反馈，"
                    "未进入 M 回位。请检查供电、急停状态和 CAN 连接。"
                ) from exc
