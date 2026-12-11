"""Resolve one USB adapter serial to its current SocketCAN interface."""
import sys
from pathlib import Path


def resolve_can(serial, net=Path("/sys/class/net")):
    matches = []
    for interface in sorted(net.iterdir()):
        if (interface / "type").read_text().strip() != "280":  # ARPHRD_CAN
            continue
        device = interface / "device"
        if not device.exists():
            continue
        usb_interface = device.resolve(strict=True)
        for parent in (usb_interface, *usb_interface.parents):
            if (parent / "idVendor").is_file() and (parent / "idProduct").is_file():
                serial_file = parent / "serial"
                if serial_file.is_file() and serial_file.read_text().strip() == serial:
                    matches.append(interface.name)
                break  # Never match the serial of an upstream hub.
    if len(matches) != 1:
        raise ValueError(f"USB-CAN {serial} 需要唯一匹配，当前匹配接口：{', '.join(matches) or '无'}")
    return matches[0]


if __name__ == "__main__":
    try:
        print(resolve_can(sys.argv[1]))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
