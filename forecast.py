import sys
from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
FIRST_FORECAST = date(2025, 1, 1)
FIRST_TEST = date(2025, 4, 1)
HISTORY = 7
PENALTIES = np.logspace(-3, 3, 25)


def day_table(path, column):
    table = pd.read_csv(path).groupby(["day", "hour"], as_index=False)[column].mean()
    values, whole = {}, set()
    for day, g in table.groupby("day"):
        v = g.sort_values("hour")[column].to_numpy(float)
        d = date.fromisoformat(day)
        if len(v) == 24:
            whole.add(d)
        elif len(v) == 23:
            v = np.insert(v, 2, (v[1] + v[2]) / 2)
        elif len(v) == 25:
            v = np.concatenate([v[:2], [(v[2] + v[3]) / 2], v[4:]])
        else:
            continue
        values[d] = v
    return values, whole


def lag(day):
    return 7 if day.isoweekday() in (1, 6, 7) else 1


def features(days, P, D, R, holiday, k, h):
    week = np.zeros(6)
    if days[k].weekday() < 6:
        week[days[k].weekday()] = 1
    prices = [P[k - lag(days[k]), h], P[k - 1, h], P[k - 2, h], P[k - 3, h], P[k - 7, h], P[k - 1, 23],
              P[k - 1].mean(), P[k - 1].min(), P[k - 1].max(), P[k - 7].mean(), P[k - 7:k, h].mean()]
    other = [D[k - 1, h], D[k - 7, h], D[k - 1].mean(), R[k - 1, h], R[k - 1].mean(), R[k - 1].max(), holiday[k]]
    return np.concatenate([prices, other, week])


def ridge(X, y, x):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1e-9] = 1.0
    model = RidgeCV(alphas=PENALTIES).fit((X - mean) / std, y)
    return model.predict((x[None, :] - mean) / std)[0]


def forecast_day(F, P, train, k):
    return np.array([ridge(F[h][train], P[train, h], F[h][k]) for h in range(24)])


def save(path, E):
    np.savetxt(path, E, delimiter=",", fmt="%.10g")


def main():
    price, whole = day_table(f"{DATA}/prezzi_nord.csv", "nord_price")
    demand, _ = day_table(f"{DATA}/demand.csv", "nord_demand")
    solar, _ = day_table(f"{DATA}/solar_radiation.csv", "solar_radiation")
    days = sorted(price)
    assert all((b - a).days == 1 for a, b in zip(days, days[1:]))
    empty = np.full(24, np.nan)
    P = np.array([price[d] for d in days])
    D = pd.DataFrame([demand.get(d, empty) for d in days]).interpolate(limit_direction="both").to_numpy()
    R = np.nan_to_num(np.array([solar.get(d, empty) for d in days]))
    italy = holidays.Italy(years=sorted({d.year for d in days}))
    holiday = [float(d in italy) for d in days]

    rows = [k for k in range(HISTORY, len(days)) if days[k] in whole]
    F = [np.array([features(days, P, D, R, holiday, k, h) if k >= HISTORY else np.zeros(24) for k in range(len(days))])
         for h in range(24)]
    targets = [k for k in rows if days[k] >= FIRST_FORECAST]
    forecasts = Parallel(n_jobs=4)(delayed(forecast_day)(F, P, [i for i in rows if i < k], k) for k in targets)
    forecast = {days[k]: np.array([float(f"{v:.6f}") for v in f]) for k, f in zip(targets, forecasts)}

    table = [(str(days[k]), h + 1, f[h], P[k, h], P[k - lag(days[k]), h] if days[k - lag(days[k])] in whole else np.nan)
             for k, f in zip(targets, forecasts) for h in range(24)]
    pd.DataFrame(table, columns=["day", "hour", "forecast", "actual", "naive"]).to_csv(
        f"{DATA}/forecast_direct.csv", index=False, float_format="%.6f")

    test = [d for d in sorted(whole) if d >= FIRST_TEST and d - timedelta(days=lag(d)) in whole and d in forecast]
    naive = np.array([price[d] - price[d - timedelta(days=lag(d))] for d in test])
    direct = np.array([price[d] - forecast[d] for d in test])
    save(f"{DATA}/naive_test.csv", naive)
    save(f"{DATA}/direct_test.csv", direct)
    with open(f"{DATA}/test_days.txt", "w") as out:
        out.write("\n".join(str(d) for d in test) + "\n")
    print(f"{len(test)} test days from {test[0]} to {test[-1]}")
    for name, E in (("naive", naive), ("direct", direct)):
        print(f"{name:<6s} MAE {np.abs(E).mean():6.2f}  RMSE {np.sqrt((E ** 2).mean()):6.2f}  mean {E.mean():6.2f}")


main()
