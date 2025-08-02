# exec3.py
import numpy as np

if __name__=='__main__':
    import matplotlib.pyplot as plt
    from simulator import Simulator, ExponentialDistribution, DeterministicDistribution, HyperExponentialDistribution, ErlangDistribution
    lam=1.0
    # サービス分布設定
    service_configs = {
        2.0: [
            ('M', ExponentialDistribution(rate=0.5)),
            ('D', DeterministicDistribution(value=2.0)),
            ('H_2', HyperExponentialDistribution(p=0.4, rate1=0.3, rate2=0.9)),
            ('E_2', ErlangDistribution(rate=1.0, k=2)),
            ('E_4', ErlangDistribution(rate=2.0, k=4)),
        ],
        1.0: [
            ('M', ExponentialDistribution(rate=1.0)),
            ('D', DeterministicDistribution(value=1.0)),
            ('H_2', HyperExponentialDistribution(p=0.4, rate1=0.6, rate2=1.8)),
            ('E_2', ErlangDistribution(rate=2.0, k=2)),
            ('E_4', ErlangDistribution(rate=4.0, k=4)),
        ],
        0.5: [
            ('M', ExponentialDistribution(rate=2.0)),
            ('D', DeterministicDistribution(value=0.5)),
            ('H_2', HyperExponentialDistribution(p=0.4,rate1=1.2,rate2=3.6)),
            ('E_2', ErlangDistribution(rate=4.0, k=2)),
            ('E_4', ErlangDistribution(rate=8.0,k=4)),
        ]
    }

    for mean, cases in service_configs.items():
        results = {}
        max_k = 0
        for name, dist in cases:
            # シミュレーション実行
            hist, _ = Simulator(
                ExponentialDistribution(rate=lam),
                dist,
                s=2,
                m=2,
                sim_time=1000000
            ).run(seed=0)
            results[name] = hist
            max_k = max(max_k, len(hist)-1)

        # プロット
        k = np.arange(0, max_k+1)
        plt.figure(figsize=(6,4))
        markers   = ['o', 's', '^', 'd', 'v']
        for i, (name, hist) in enumerate(results.items()):
            plt.plot(k,hist,marker=markers[i],linestyle='-', label=f'{name}')
            print(f"{name}: {hist.tolist()}")

        plt.xlabel('Number in System')
        plt.ylabel('Probability')
        plt.xticks(k)
        plt.ylim(0, .65)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'mg_2_{mean}.png', dpi=300, bbox_inches='tight')
        plt.show()