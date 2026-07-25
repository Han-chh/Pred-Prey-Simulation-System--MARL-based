import numpy as np

class RunningMean:
    def __init__(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        if value is None:
            return
        if isinstance(value, (list, tuple, np.ndarray)):
            val = float(np.mean(value))
        else:
            val = float(value)
        self.sum += val * n
        self.count += n

    def mean(self):
        if self.count <= 0:
            return 0.0
        return self.sum / self.count

    def reset(self):
        self.sum = 0.0
        self.count = 0

class RunningEMA:
    def __init__(self, alpha=0.1):
        self.alpha = float(alpha)
        self.value = 0.0
        self.initialized = False

    def update(self, value):
        if value is None:
            return
        val = float(value)
        if not self.initialized:
            self.value = val
            self.initialized = True
        else:
            self.value = (1 - self.alpha) * self.value + self.alpha * val

    def get(self):
        return self.value

class RunningHistogramBuffer:
    def __init__(self, maxlen=10000):
        self.maxlen = int(maxlen)
        self.values = []

    def update(self, values):
        if values is None:
            return
        arr = np.asarray(values).reshape(-1)
        if arr.size == 0:
            return
        self.values.extend(arr.tolist())
        if len(self.values) > self.maxlen:
            self.values = self.values[-self.maxlen:]

    def get(self):
        return np.asarray(self.values, dtype=np.float32)

    def reset(self):
        self.values = []

class MetricsRegistry:
    def __init__(self, hist_maxlen=10000):
        self.scalars = {}
        self.hists = {}
        self.flush_count = 0
        self.hist_maxlen = hist_maxlen

    def update_scalar(self, tag, value, n=1):
        if tag not in self.scalars:
            self.scalars[tag] = RunningMean()
        self.scalars[tag].update(value, n)

    def update_hist(self, tag, values):
        if tag not in self.hists:
            self.hists[tag] = RunningHistogramBuffer(self.hist_maxlen)
        self.hists[tag].update(values)

    def flush(self, writer, step, hist_every=10):
        for tag, stat in self.scalars.items():
            writer.add_scalar(tag, stat.mean(), step)
        if hist_every and self.flush_count % hist_every == 0:
            for tag, hist in self.hists.items():
                values = hist.get()
                if values.size > 0:
                    writer.add_histogram(tag, values, step)
        self.flush_count += 1

    def reset(self):
        for stat in self.scalars.values():
            stat.reset()
        for hist in self.hists.values():
            hist.reset()
