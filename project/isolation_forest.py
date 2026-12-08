import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


FEATURES = ['TotalAmount', 'Discount']
N_ESTIMATORS = 100
MAX_SAMPLES = 256
CONTAMINATION = 0.01
RANDOM_STATE = 42


def iqr_mask(values):
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    return (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)


def iqr_bounds(values):
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def json_value(value):
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return round(float(value), 4)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    return value


def find_anomalous_orders(df, limit=10):
    missing = [column for column in FEATURES if column not in df.columns]

    if missing:
        raise ValueError(f"Нет столбцов: {', '.join(missing)}")

    if limit < 1 or limit > 100:
        raise ValueError('limit должен быть от 1 до 100')

    data = df[FEATURES].apply(pd.to_numeric, errors='coerce')
    valid = data.notna().all(axis=1)
    X = data[valid]

    if len(X) < 2:
        raise ValueError('Недостаточно данных для Isolation Forest')

    max_samples = min(MAX_SAMPLES, len(X))

    iqr_flag = iqr_mask(X['TotalAmount']) | iqr_mask(X['Discount'])

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=max_samples,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE
    )
    model.fit(X)

    anomaly_score = -model.score_samples(X)
    label = model.predict(X)

    ranked = df.loc[X.index].copy()
    ranked['anomaly_score'] = anomaly_score
    ranked['label'] = label
    ranked['iqr_flag'] = iqr_flag.to_numpy()
    ranked['rank'] = ranked['anomaly_score'].rank(
        ascending=False,
        method='first'
    ).astype(int)

    columns = [
        'OrderID',
        'OrderDate',
        'CustomerID',
        'ProductName',
        'Quantity',
        *FEATURES
    ]
    columns = [column for column in columns if column in ranked.columns]

    anomalies = []

    for _, row in ranked.nsmallest(limit, 'rank').iterrows():
        record = {
            column: json_value(row[column])
            for column in columns
        }

        record['iqr_flag'] = bool(row['iqr_flag'])
        record['anomaly_score'] = round(float(row['anomaly_score']), 4)
        record['label'] = int(row['label'])
        record['rank'] = int(row['rank'])

        anomalies.append(record)

    bounds = {
        column: {
            'lower': round(iqr_bounds(X[column])[0], 2),
            'upper': round(iqr_bounds(X[column])[1], 2)
        }
        for column in FEATURES
    }

    return {
        'features': FEATURES,
        'rows_analyzed': int(len(X)),
        'n_estimators': N_ESTIMATORS,
        'max_samples': int(max_samples),
        'contamination': CONTAMINATION,
        'threshold': round(float(-model.offset_), 4),
        'flagged_count': int((label == -1).sum()),
        'medians': {
            column: round(float(X[column].median()), 2)
            for column in FEATURES
        },
        'iqr_bounds': bounds,
        'iqr_flagged_in_top': int(sum(item['iqr_flag'] for item in anomalies)),
        'anomalies': anomalies
    }