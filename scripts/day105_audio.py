"""Conservative frame-aligned echo rejection for the phone development lab."""
import base64
from collections import deque
import json
import struct


def samples(frame):
    return struct.unpack("<%dh" % (len(frame)//2), frame)


class EchoWindow:
    """Match only strong, nearly identical attenuated copies of recent playback."""
    def __init__(self):
        self.reference = deque(maxlen=25)
        self.suppressed = 0

    def clear(self):
        self.reference.clear()

    def remember(self, message, width):
        data = base64.b64decode(json.loads(message)["media"]["payload"], validate=True)
        if width not in (320, 640) or not 0 < len(data) <= width*5 or len(data)%width:
            raise ValueError("Bad playback reference")
        for i in range(0,len(data),width):
            source = samples(data[i:i+width])
            if max(source) - min(source) >= 1000:
                self.reference.append((source, sum(x*x for x in source), 0))

    def filter(self, frame):
        if not self.reference:
            return frame
        # Discard references after 500 ms of incoming audio even on a silent line.
        self.reference = deque(((ref,energy,age+1) for ref,energy,age in self.reference
                                if age < 25), maxlen=25)
        incoming = samples(frame)
        power = sum(x*x for x in incoming)
        if power < 450**2 * len(incoming):
            return frame
        for ref, energy, _ in self.reference:
            if len(ref) != len(incoming) or power > energy or power*400 < energy:
                continue
            dot = sum(x*y for x,y in zip(ref,incoming))
            # Require positive correlation and residual RMS below speech onset.
            if dot > 0 and dot*dot*1000 >= 995*energy*power and (
                    energy*power-dot*dot < energy*len(incoming)*200**2):
                self.suppressed += 1
                return bytes(len(frame))
        return frame
