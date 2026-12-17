"""Read-only NEXT inference subprocess. No device commands or ROS publishers."""
import os
import socket
import sys
import time

from can_by_serial import resolve_can
from .feedback import load_feedback_model
from .impedance_link import MAX_AGE_NS, READY, SAMPLE, GRU_READY, GRU_SAMPLE, CAL_READY, CAL_REQUEST, CAL_SAMPLE
from .stream import Decoder, listen


def packet(row, monitor, observer=None, request=0):
    if row is None:
        if observer is not None:
            observer.reset()
        return b'-'
    stamp, values = row
    residual = monitor.update(stamp, values)
    if observer is not None:
        score = observer.update(stamp, values, request) if hasattr(observer,'token') else observer.update(stamp, values)
    if residual is None or not -2_000_000 <= time.time_ns()-stamp <= MAX_AGE_NS:
        return b'-'
    if observer is not None:
        if hasattr(observer,'token'):
            return CAL_SAMPLE.pack(stamp, *values[0], *values[2], *residual, score, observer.token)
        return GRU_SAMPLE.pack(stamp, *values[0], *values[2], *residual, score)
    return SAMPLE.pack(stamp, *values[0], *values[2], *residual)


def main():
    binding = os.environ['NERO_RIGHT_FOLLOWER_CAN']
    monitor = load_feedback_model(binding)
    args = sys.argv[1:]
    observer = None
    calibrated = args[:1] == ['--calibrated']
    if calibrated or args[:1] == ['--gru']:
        args = args[1:]
        import numpy as np
        import torch
        from .release_gru import LoadObserver
        torch.set_num_threads(1)
        if calibrated:
            from .release_calibration import CalibratedObserver
            observer = CalibratedObserver()
            observer.model.update(0, np.zeros((4,7), dtype=np.float32))
        else:
            observer = LoadObserver()
            observer.update(0, np.zeros((4,7), dtype=np.float32))
        observer.reset()
    if args == ['--check']:
        if observer is not None:
            print(('NEXT V3.1' if calibrated else 'NEXT V3.0')+' GRU 权重、模型、绑定校验通过，未连接 CAN')
            return
        print('NEXT V2.1 模型和绑定校验通过，未连接 CAN')
        return
    fd, expected = args
    interface = resolve_can(binding[7:]) if binding.startswith('serial:') else binding
    if not interface or interface != expected:
        raise ValueError('NEXT 与驱动的右从臂接口不一致')
    with socket.socket(fileno=int(fd)) as peer:
        rows = listen(interface, Decoder('mit'))
        next(rows)  # ensure the passive listener is bound before enabling
        peer.sendall(CAL_READY if calibrated else (GRU_READY if observer is not None else READY))
        peer.setblocking(False)
        for row in rows:
            try:
                request = 0
                if calibrated:
                    try:
                        msg = peer.recv(CAL_REQUEST.size+1)
                    except BlockingIOError:
                        pass
                    else:
                        if len(msg) != CAL_REQUEST.size:
                            break
                        request, = CAL_REQUEST.unpack(msg)
                peer.send(packet(row, monitor, observer, request))
            except BlockingIOError:
                continue
            except (BrokenPipeError, ConnectionResetError):
                return


if __name__ == '__main__':
    main()
