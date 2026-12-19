<p align="center">
  <img src="docs/project-icon.svg" alt="How Long Is Long-Term Connectedness?" width="120">
</p>

<p align="center">
  <a href="docs/RESEARCH.md"><img src="https://img.shields.io/badge/Research-Guide-2463C5.svg" alt="Research Guide"></a>
  <a href="code/"><img src="https://img.shields.io/badge/Source-Code-0B806F.svg" alt="Source Code"></a>
  <a href="notes/"><img src="https://img.shields.io/badge/Study-Notes-7247B5.svg" alt="Study Notes"></a>
  <a href="work/results/"><img src="https://img.shields.io/badge/Study-Results-AC521E.svg" alt="Study Results"></a>
</p>

# How Long Is Long-Term Connectedness?

> **Z. Zhang, S. S. Dangado and H. Ibrahim** · Replication materials for a manuscript submitted to *International Review of Economics and Finance*
>
> A large long-term share in a volatility network can reflect slow spillovers, shifts in the average level of volatility, or the way a model weights past observations. This study examines how to tell these effects apart.
>
> - 📈 **Market evidence** covers hourly crypto volatility and implied-volatility indices.
> - 🧪 **Simulations** compare known slow dynamics and level drift.
> - ⏳ **Predictive likelihood** guides the choice of how quickly older observations lose weight.

## 📦 What's included

- [x] [Connectedness estimators and data preparation](code/) with [replication summaries](work/results/)
- [x] [Population analysis, decay selection and TVP-HAR-VAR experiments](iref/code/)
- [x] [Results behind the paper's tables and figures](iref/results/)

[Full research guide](docs/RESEARCH.md)

## 🚀 Quick start

<details>
<summary>Clone the repository</summary>

```bash
git clone https://github.com/hamzalabwork-sudo/long-term-connectedness.git
cd long-term-connectedness
```

</details>

Explore the [saved results](iref/results/) without a download. To prepare the hourly market panels, start at the repository root with Python and Bash. The scripts use the CPU by default.

```bash
python -m pip install -r requirements.txt
cd work
for ex in binance okx bitget bitfinex bybit; do
  python ../code/full_download.py --exchange "$ex"
done
python ../code/build_rv.py
python ../code/build_rv.py --max-gap 0 --tag causal
```

The first panel supports the connectedness estimates. The second uses only data available at each forecast origin for forecasts and decay selection. See the [data guide](work/data/README.md) and [forecast design](notes/).

## 📊 From the research question to the exhibits

The study examines full-sample centring and the ability of short lag structures and estimation windows to capture slow changes. Run the new analyses from `iref/` after preparing data in `work/`.

| Question | Analysis | Exhibit |
|---|---|---|
| How much bias does centring introduce? | [Predicted and estimated gap](iref/code/predict_gap.py) | Table 4, Panel B |
| Which decay rates predict best? | [Half-life selection](iref/code/select_halflife.py) | Table 5 |
| Does a longer lag structure help? | [TVP-HAR-VAR simulation](iref/code/sim_harvar.py) | Figure 3 |
| How much slow variation comes from drift? | [Indirect inference](iref/code/match_indirect.py) | Table 7 and Figure 5 |

The Python port of [ConnectednessApproach](https://cran.r-project.org/package=ConnectednessApproach) agreed with the R implementation to within 3 × 10⁻¹⁰ for coefficients and 6 × 10⁻⁶ for connectedness measures.

## 📝 Citation and license

Zhang, Z., Dangado, S. S., and Ibrahim, H. *How long is long-term connectedness? Centring, lag structure and window length in TVP-VAR frequency spillovers.* Manuscript submitted to *International Review of Economics and Finance*.

The code uses the [MIT License](LICENSE). Obtain raw market observations from the exchanges and implied-volatility indices from FRED.

## 📬 Contact

For questions about the study or its implementation, [open an issue](https://github.com/hamzalabwork-sudo/long-term-connectedness/issues).
