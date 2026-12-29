"""Cancel the playback signal carried in the USB array's synchronized capture frames."""

import ctypes as ct

import numpy as np


class HardwareEcho:
    """One 20 ms frame of 16 kHz speech and its hardware playback reference."""

    def __init__(self, samples=320):
        dsp = self.dsp = ct.CDLL("libspeexdsp.so.1")
        pointer = ct.c_void_p
        for init in (dsp.speex_echo_state_init, dsp.speex_preprocess_state_init):
            init.argtypes = (ct.c_int, ct.c_int)
            init.restype = pointer
        for free in (dsp.speex_echo_state_destroy, dsp.speex_preprocess_state_destroy):
            free.argtypes = (pointer,)
            free.restype = None
        for ctl in (dsp.speex_echo_ctl, dsp.speex_preprocess_ctl):
            ctl.argtypes = (pointer, ct.c_int, pointer)
            ctl.restype = ct.c_int
        dsp.speex_echo_cancellation.argtypes = (pointer, pointer, pointer, pointer)
        dsp.speex_echo_cancellation.restype = None
        dsp.speex_preprocess_run.argtypes = (pointer, pointer)
        dsp.speex_preprocess_run.restype = ct.c_int

        self.samples = samples
        self.far_envelope = 0
        self.echo = dsp.speex_echo_state_init(samples, 3200)
        self.pre = dsp.speex_preprocess_state_init(samples, 16000)
        if not self.echo or not self.pre:
            self.close()
            raise OSError("Could not initialize the USB echo filter")
        # SpeexDSP echo and preprocessor control requests.
        if (dsp.speex_echo_ctl(self.echo, 24, ct.byref(ct.c_int(16000)))
                or dsp.speex_preprocess_ctl(self.pre, 24, self.echo)
                or dsp.speex_preprocess_ctl(self.pre, 20, ct.byref(ct.c_int(-60)))
                or dsp.speex_preprocess_ctl(self.pre, 22, ct.byref(ct.c_int(-30)))):
            self.close()
            raise OSError("Could not configure the USB echo filter")

    def close(self):
        if self.pre:
            self.dsp.speex_preprocess_state_destroy(self.pre)
            self.pre = None
        if self.echo:
            self.dsp.speex_echo_state_destroy(self.echo)
            self.echo = None

    def process(self, frame):
        if frame.shape != (self.samples, 6) or frame.dtype != np.int16 or not self.echo:
            raise ValueError("Expected a six-channel USB capture frame")
        reference = np.ascontiguousarray(frame[:, 5])
        # The array's automatic gain on channel zero can amplify residual echo.
        # Use the unprocessed array sum to estimate echo during far-end speech.
        mic = np.rint(frame[:, 1:5].mean(axis=1)).astype(np.int16)
        self.far_envelope = max(float(np.sqrt(np.mean(reference.astype(np.float32)**2))), self.far_envelope * .92)
        result = np.empty_like(mic)
        self.dsp.speex_echo_cancellation(self.echo, mic.ctypes.data, reference.ctypes.data, result.ctypes.data)
        self.dsp.speex_preprocess_run(self.pre, result.ctypes.data)
        if self.far_envelope < 12:
            return np.ascontiguousarray(frame[:, 0]).tobytes()
        power = float(np.sqrt(np.mean(result.astype(np.float32)**2)))
        gain = power**2 / (power**2 + self.far_envelope**2)
        return np.rint(result * gain).astype(np.int16).tobytes()
