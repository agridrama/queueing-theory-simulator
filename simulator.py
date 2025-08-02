# simulator.py
import heapq
import random
import numpy as np

class Distribution:
    def sample(self):
        raise NotImplementedError
    def mean(self):
        raise NotImplementedError

class ExponentialDistribution(Distribution):
    def __init__(self, rate):
        self.rate = rate
    def sample(self):
        return random.expovariate(self.rate)
    def mean(self):
        return 1 / self.rate

class DeterministicDistribution(Distribution):
    def __init__(self, value):
        self.value = value
    def sample(self):
        return self.value
    def mean(self):
        return self.value

class HyperExponentialDistribution(Distribution):
    def __init__(self, p, rate1, rate2):
        self.p = p
        self.r1 = rate1
        self.r2 = rate2
    def sample(self):
        return random.expovariate(self.r1) if random.random() < self.p else random.expovariate(self.r2)
    def mean(self):
        return self.p/self.r1 + (1-self.p)/self.r2

class ErlangDistribution(Distribution):
    def __init__(self, rate, k):
        self.rate = rate
        self.k = k
    def sample(self):
        return sum(random.expovariate(self.rate) for _ in range(self.k))
    def mean(self):
        return self.k / self.rate

class Simulator:
    def __init__(self, arrival_dist, service_dist, s=1, m=None,
                 sim_time=1000_000, warmup=10000, sampling_interval=1.0):
        self.arrival_dist     = arrival_dist
        self.service_dist     = service_dist
        self.s                = s
        self.m                = m
        self.sim_time         = sim_time
        self.warmup           = warmup
        self.sampling_interval= sampling_interval

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
        self.clock      = 0.0
        self.event_list = [(self.arrival_dist.sample(), 'arrival')]
        self.busy       = 0
        self.queue      = []
        self.samples    = []
        self.blocked    = 0
        self.arrivals   = 0

    def run(self, seed=None, is_PASTA=False):
        self.reset(seed)
        next_sample = self.warmup
        while self.event_list and self.clock < self.sim_time:
            t, typ = heapq.heappop(self.event_list)
            self.clock = t

            if not is_PASTA: # PASTA性質を利用しない場合
                while self.clock >= next_sample and next_sample < self.sim_time:
                    self.samples.append(self.busy + len(self.queue))
                    next_sample += self.sampling_interval

            if typ == 'arrival':
                self.arrivals += 1
                if is_PASTA and self.clock >= self.warmup:
                    n_sys = self.busy + len(self.queue)
                    self.samples.append(n_sys)
                heapq.heappush(self.event_list,
                               (self.clock + self.arrival_dist.sample(), 'arrival'))
                # 呼損判定
                if self.m is not None and (self.busy + len(self.queue)) >= self.s + self.m:
                    self.blocked += 1
                else:
                    if self.busy < self.s:
                        self.busy += 1
                        heapq.heappush(self.event_list,
                                       (self.clock + self.service_dist.sample(), 'departure'))
                    else:
                        self.queue.append(self.clock)

            else:  # departure
                if self.queue:
                    self.queue.pop(0)
                    heapq.heappush(self.event_list,
                                   (self.clock + self.service_dist.sample(), 'departure'))
                else:
                    self.busy -= 1

        # 定常状態頻度の計算
        if self.samples:
            maxk = max(self.samples)
            hist = np.bincount(self.samples, minlength=maxk+1) / len(self.samples)
        else:
            hist = np.array([])
        blocking_rate = self.blocked / self.arrivals if self.arrivals else 0
        return hist, blocking_rate