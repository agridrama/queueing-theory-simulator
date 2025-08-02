# exec2.py
import math

if __name__=='__main__':
    import matplotlib.pyplot as plt
    from simulator import Simulator, ExponentialDistribution, DeterministicDistribution, HyperExponentialDistribution, ErlangDistribution
    service_configs = {
        1.0: [
            ('M', ExponentialDistribution(rate=1.0)),
            ('D', DeterministicDistribution(value=1.0)),
            ('H_2', HyperExponentialDistribution(p=0.4, rate1=0.6, rate2=1.8)),
            ('E_2', ErlangDistribution(rate=2.0, k=2))
            ('E_4', ErlangDistribution(rate=4.0, k=4)),
        ],
        0.5: [
            ('M', ExponentialDistribution(rate=2.0)),
            ('D', DeterministicDistribution(value=0.5)),
            ('H_2', HyperExponentialDistribution(p=0.4,rate1=1.2,rate2=3.6)),
            ('E_2', ErlangDistribution(rate=4.0, k=2))
            ('E_4', ErlangDistribution(rate=8.0,k=4)),
        ]
    }
    s_vals=[1,3]
    lam=1.0
    for s in s_vals:
        for mean, cases in service_configs.items():
            for name, dist in cases:
                # シミュレーション実行
                sim = Simulator(
                    ExponentialDistribution(rate=lam),
                    dist,
                    s=s,
                    m=0,
                    sim_time=1000000
                )
                _, block = sim.run(seed=0)
                print(f's={s}, a={mean*lam}, {name} block={block}')
            a = lam * mean
            # Erlang B formula
            B = a**s/math.factorial(s) / sum(a**k / math.factorial(k) for k in range(s+1))
            print(f'Erlang B formula for s={s}, a={a}: {B:.4f}')