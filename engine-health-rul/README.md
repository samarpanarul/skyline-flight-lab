# Engine health: baseline RUL model

Predicts remaining useful life (RUL, in flight cycles) for turbofan engines using the
NASA C-MAPSS simulated degradation dataset (`data/`, from NASA's PCoE repository).

Demonstration on simulated data only. Not for use on real aircraft.

## Get the data

The NASA dataset is not included in this repository. Download it from NASA and unzip it into `data/`:

    mkdir -p data
    curl -L -o data/CMAPSSData.zip https://data.nasa.gov/docs/legacy/CMAPSSData.zip
    unzip data/CMAPSSData.zip -d data

Check the dataset's licence on the [NASA page](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) before reuse.

## Run

    pip install -r requirements.txt
    python src/train_rul.py FD001
    python src/train_lstm.py FD001

## Results

Baseline is gradient boosting (`src/train_rul.py`). LSTM is `src/train_lstm.py`, which uses 30-cycle windows.
Both use the same data, target, held-out split and scoring. Each LSTM number comes from one training run.

### Official test set (test RMSE in cycles; NASA score, lower is better)

| Subset | Baseline RMSE | Baseline NASA score | LSTM RMSE | LSTM NASA score | Naive RMSE |
|---|---|---|---|---|---|
| FD001 | 17.9 | 781 | 16.1 | 525 | 40.1 |
| FD002 | 16.5 | 1,330 | not run | not run | 42.9 |
| FD003 | 17.2 | 675 | not run | not run | 39.2 |
| FD004 | 17.5 | 1,656 | not run | not run | 43.0 |

Naive RMSE is the error of always guessing the average remaining life.

## Limitations

- Simulated data only. FD001 and FD003 have one operating condition; FD002 and FD004 have six, so results are not directly comparable across subsets.
- LSTM run once on FD001 only, with one random seed, so the gap to the baseline may partly be noise.
- No hyperparameter tuning for either model.
- No uncertainty estimates, so predictions do not indicate how confident the model is.
