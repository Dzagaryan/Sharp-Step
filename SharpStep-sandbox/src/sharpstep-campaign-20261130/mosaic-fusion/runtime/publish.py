"""Full RGB payload and a monotonic-clock acceptance timestamp from a different local process."""

import multiprocessing as mp
import os, struct, zlib, time
from camera import H, W

HDR = struct.Struct("<QqBQ")
ACK = struct.Struct("<QQIB")


def receive(rd, buf):
    view = memoryview(buf)
    while view:
        used = os.readv(rd, [view])
        if not used:
            return False
        view = view[used:]
    return True


def write(fd, buf):
    view = memoryview(buf).cast("B")
    while view:
        view = view[os.write(fd, view) :]


def read_loop(rd, ack, tx, rx):
    os.close(tx)
    os.close(rx)
    header = bytearray(HDR.size)
    rgb = bytearray(H * W * 3)
    kept = bytearray(len(rgb))
    prev = None
    choice = 0
    while receive(rd, header):
        seq, frame, stage, deadline = HDR.unpack(header)
        if stage == 2:
            break
        assert receive(rd, rgb)
        assert stage == 0 or prev == (frame, 0)
        if stage == 0:
            choice = 0
        crc = zlib.crc32(rgb)
        at = time.perf_counter_ns()
        if at <= deadline:
            kept, rgb = rgb, kept
            choice = stage + 1
        prev = (frame, stage)
        write(ack, ACK.pack(seq, at, crc, choice))
    os.close(rd)
    os.close(ack)


class Link:
    def __init__(self):
        rd, self.tx = os.pipe()
        self.rx, ack = os.pipe()
        self.seq = 0
        self.deadline = 2**63 - 1
        self.active_id = None
        self.selected = "none"
        self.reader = mp.get_context("fork").Process(
            target=read_loop, args=(rd, ack, self.tx, self.rx), daemon=True
        )
        self.reader.start()
        os.close(rd)
        os.close(ack)

    def begin(self, frame, ready_ns, budget_ms):
        self.active_id = frame
        self.deadline = int(ready_ns + 1e6 * budget_ms)

    def send(self, frame, stage, rgb):
        if self.active_id is not None and frame != self.active_id:
            raise ValueError("begin each new frame with its ready time")
        self.seq += 1
        write(
            self.tx, HDR.pack(self.seq, frame, int(stage == "candidate"), self.deadline)
        )
        write(self.tx, rgb)
        r = bytearray(ACK.size)
        assert receive(self.rx, r)
        seq, at, crc, choice = ACK.unpack(r)
        assert seq == self.seq
        self.selected = ("none", "base", "candidate")[choice]
        return at, crc

    def close(self):
        write(self.tx, HDR.pack(0, 0, 2, 0))
        self.reader.join(5)
        os.close(self.tx)
        os.close(self.rx)
        assert self.reader.exitcode == 0
