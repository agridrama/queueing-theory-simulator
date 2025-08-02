# exec1.py
import numpy as np
from scipy.stats import poisson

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
                s=10000, # 今回のパラメタ設定では無限サーバ系として十分な大きさ
                m=None,
                sim_time=1000000
            ).run(seed=0)
            results[name] = hist
            max_k = max(max_k, len(hist)-1)

        # プロット
        k = np.arange(0, max_k+1)
        n = len(results)
        width = 0.8 / n

        plt.figure(figsize=(6,4))
        markers   = ['o', 's', '^', 'd', 'v']
        for i, (name, hist) in enumerate(results.items()):
            if len(hist) < max_k + 1:
                hist = np.pad(hist, (0, max_k + 1 - len(hist)), 'constant')
            plt.plot(k,hist,marker=markers[i],linestyle='-',label=f'{name}')
            print(f"{name}: {hist.tolist()}")
        # 理論
        a = lam * mean
        plt.plot(k, poisson.pmf(k, a), 'k--', label='Poisson')

        plt.xlabel('Number in System')
        plt.ylabel('Probability')
        plt.xticks(k)
        plt.ylim(0, .65)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'mg_inf_{mean}.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()