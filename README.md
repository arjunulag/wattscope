# wattscope

A small audit of where the energy in AI inference actually goes, built from public
GPU energy measurements.

## Why I built this

I kept reading that the way to cut AI energy use is to use a smaller model. That
sounded like a testable claim rather than a fact, and there is a public dataset of
measured GPU energy sitting right there. So I pulled it down and checked how much of
the variation in energy parameter count really explains.

The answer is: less than half. The spread that is left over is large, and it is a
lever you can pull without giving anything up in model size.

## What it does

It takes the AI Energy Score `results_v0` dataset, which holds measured GPU energy
for 153 model-and-task pairs, and answers four questions:

1. How steeply does energy grow with model size, overall and per task?
2. How much of the spread in energy does size explain?
3. At the same task and the same size, how far apart are the best and worst models?
4. If every model were swapped for the most efficient model of its own size and
   task, how much energy would the same workload use?

Then it writes a static report page with the charts.

## How it works

1. `src/fetch_results.py` downloads each model's `results.json` from the public
   dataset and flattens them into `results/raw_measurements.csv`.
2. `src/wattscope.py` holds the math: a least-squares fit of log energy against log
   parameters, half-decade size bands, the worst-over-best ratio inside each band,
   and the swap-to-best-in-band total.
3. `src/analyze.py` runs that over the CSV and writes `results/summary.json`.
4. `src/make_report.py` renders `site/index.html` from the summary. Every number and
   every chart coordinate on the page comes out of that file.

## Results

From the 153 measurements, covering 153 models across 10 tasks:

| Question | Answer |
|---|---|
| Pooled exponent of energy against parameter count | 0.88 |
| Pooled R² | 0.60 |
| Tasks where energy grows slower than size | 8 of 10 |
| Median energy gap between same-task, same-size models | 2.2x |
| Largest such gap | 99x |
| Energy saved by swapping each model for the best in its band | 42% (14.8 kWh to 8.6 kWh) |
| Median float32-to-float16 energy ratio, matched task and size | 0.92x |

The last row is the one I did not expect. Half precision was supposed to be the easy
win, and across matched size bands the float32 models came out slightly lower. These
are different models rather than the same model run twice, so it is not a verdict on
precision. It says that at this level of measurement, which model you pick matters
more than the precision flag.

## Limitations

- I did not measure any energy myself. Every number is computed from the public
  dataset. The analysis ran on a Windows laptop with no discrete GPU, so no GPU,
  power meter or data center was involved on my side.
- Energy is compared, quality is not. The dataset carries no accuracy score, so the
  lowest-energy model in a band may well give worse answers. The 42% figure is an
  upper bound on what model choice alone could do, not a free saving.
- Each measurement is one model on one task on the benchmark's own hardware. It is
  not a production serving mix, and it says nothing about batching or utilization.
- Some tasks are thin. Summarization and object detection have six models each, so
  their fitted exponents are weak.
- Question answering mixes small encoders with large generative models, which is why
  its within-task spread runs to four orders of magnitude.
- Parameter count is the dataset's own figure. Mixture-of-experts models are counted
  by total parameters, not active ones.

## How to run it

```
pip install -r requirements-dev.txt
python src/fetch_results.py     # writes results/raw_measurements.csv
python src/analyze.py           # writes results/summary.json
python src/make_report.py       # writes site/index.html
python -m pytest tests -q
```

The CSV is committed, so steps 2 to 4 work offline. Step 1 only needs to be rerun
when the upstream dataset changes.

## Data and privacy

The only input is the public
[AI Energy Score results_v0](https://huggingface.co/datasets/AIEnergyScore/results_v0)
dataset, downloaded over plain HTTPS with no key. No personal data is read or
stored, and nothing is sent anywhere.
