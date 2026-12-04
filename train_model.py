"""Compare credit-default models and select a validation-cost policy."""
import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parent
TARGET = 'default payment next month'
SOURCE = ['LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE'] + [f'PAY_{i}' for i in (0,2,3,4,5,6)] + [f'BILL_AMT{i}' for i in range(1,7)] + [f'PAY_AMT{i}' for i in range(1,7)]
RAW = ['LIMIT_BAL'] + [f'PAY_{i}' for i in (0,2,3)] + [f'BILL_AMT{i}' for i in range(1,4)] + [f'PAY_AMT{i}' for i in range(1,4)]
SIX_RAW = ['LIMIT_BAL'] + [f'BILL_AMT{i}' for i in range(1,7)] + [f'PAY_AMT{i}' for i in range(1,7)]
SIX_ENGINEERED = ['avg_bill_limit_ratio','max_bill_limit_ratio','avg_payment_amount',
                  'payment_variability','bill_change','aggregate_payment_bill_ratio']
ENGINEERED = ['avg_bill_limit_ratio','max_bill_limit_ratio','late_payment_frequency','max_repayment_delay','avg_payment_amount','payment_variability','bill_change','aggregate_payment_bill_ratio']
NUMS = RAW + ENGINEERED

class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Deterministic row features; fitted statistics live in later pipeline steps."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        d = X.copy()
        for c in RAW:
            d[c] = pd.to_numeric(d[c], errors='coerce')
        d.loc[d.LIMIT_BAL <= 0, 'LIMIT_BAL'] = np.nan
        delays = d[[f'PAY_{i}' for i in (0,2,3)]]
        for c in delays:
            d.loc[~d[c].between(-2,8), c] = np.nan
        bills = d[[f'BILL_AMT{i}' for i in range(1,4)]]
        pays = d[[f'PAY_AMT{i}' for i in range(1,4)]]
        for c in pays:
            d.loc[d[c] < 0, c] = np.nan
        limit = d.LIMIT_BAL
        ratios = bills.div(limit, axis=0)
        d['avg_bill_limit_ratio'] = ratios.mean(axis=1)
        d['max_bill_limit_ratio'] = ratios.max(axis=1)
        d['late_payment_frequency'] = delays.gt(0).sum(axis=1).div(delays.notna().sum(axis=1).replace(0,np.nan))
        d['max_repayment_delay'] = delays.max(axis=1)
        d['avg_payment_amount'] = pays.mean(axis=1)
        d['payment_variability'] = pays.std(axis=1).fillna(0)
        d['bill_change'] = d.BILL_AMT1 - d.BILL_AMT3
        d['aggregate_payment_bill_ratio'] = pays.sum(axis=1, min_count=1).div(bills.clip(lower=0).sum(axis=1, min_count=1).clip(lower=1))
        return d[NUMS].replace([np.inf,-np.inf],np.nan)

class SixMonthFeatureBuilder(BaseEstimator, TransformerMixin):
    """Six months of bills and payments; no repayment-status codes inferred."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        d = X.copy()
        for column in SIX_RAW:
            d[column] = pd.to_numeric(d[column], errors='coerce')
        d.loc[d.LIMIT_BAL <= 0, 'LIMIT_BAL'] = np.nan
        bills = d[[f'BILL_AMT{i}' for i in range(1,7)]]
        payments = d[[f'PAY_AMT{i}' for i in range(1,7)]]
        for column in payments:
            d.loc[d[column] < 0, column] = np.nan
        ratios = bills.div(d.LIMIT_BAL, axis=0)
        d['avg_bill_limit_ratio'] = ratios.mean(axis=1)
        d['max_bill_limit_ratio'] = ratios.max(axis=1)
        d['avg_payment_amount'] = payments.mean(axis=1)
        d['payment_variability'] = payments.std(axis=1).fillna(0)
        d['bill_change'] = d.BILL_AMT1 - d.BILL_AMT6
        d['aggregate_payment_bill_ratio'] = payments.sum(axis=1, min_count=1).div(
            bills.clip(lower=0).sum(axis=1, min_count=1).clip(lower=1))
        return d[SIX_RAW + SIX_ENGINEERED].replace([np.inf,-np.inf],np.nan)

def make_six_month_pipeline(name):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                        ('scale', StandardScaler())])
    preprocess = ColumnTransformer([('numeric', numeric, SIX_RAW + SIX_ENGINEERED)])
    estimators = {
        'Logistic Regression': LogisticRegression(max_iter=1500, random_state=42),
        'SVM': CalibratedClassifierCV(LinearSVC(dual=False, max_iter=3000, random_state=42), method='sigmoid', cv=3),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=160, min_samples_leaf=25, n_jobs=1, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=120, learning_rate=.06, max_depth=3, min_samples_leaf=40, random_state=42),
    }
    return Pipeline([('features', SixMonthFeatureBuilder()), ('preprocess', preprocess),
                     ('model', estimators[name])])

def load_data(path):
    d = pd.read_excel(path, header=1, engine='xlrd')
    if set(d.columns) != set(SOURCE+['ID',TARGET]) or len(d) == 0:
        raise ValueError('Unexpected UCI workbook schema; check header=1')
    if d.ID.isna().any() or d.ID.duplicated().any():
        raise ValueError('Missing or duplicate IDs')
    y = pd.to_numeric(d[TARGET], errors='raise')
    if y.isna().any() or not y.isin([0,1]).all():
        raise ValueError('Target must be binary and complete')
    return d[RAW], y.astype(int)

def make_pipeline(name):
    numeric = Pipeline([('impute',SimpleImputer(strategy='median', add_indicator=True)),('scale',StandardScaler())])
    prep = ColumnTransformer([('numeric',numeric,NUMS)])
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1500, random_state=42),
        'SVM': CalibratedClassifierCV(LinearSVC(dual=False, max_iter=3000, random_state=42), method='sigmoid', cv=3),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=160, min_samples_leaf=15, max_features='sqrt', n_jobs=1, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=140, learning_rate=.06, max_depth=3, min_samples_leaf=40, random_state=42),
    }
    return Pipeline([('features',FeatureBuilder()),('preprocess',prep),('model',models[name])])

def evaluate(y, prob, threshold, fp_cost, fn_cost):
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)), 'precision':float(precision_score(y,pred,zero_division=0)), 'recall':float(recall_score(y,pred,zero_division=0)), 'f1':float(f1_score(y,pred,zero_division=0)), 'roc_auc':float(roc_auc_score(y,prob)), 'pr_auc':float(average_precision_score(y,prob)), 'brier_score':float(brier_score_loss(y,prob)), 'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]], 'false_positives':int(fp), 'false_negatives':int(fn), 'business_cost':float(fp*fp_cost+fn*fn_cost)}

def calibration_audit(y, prob, train_rate):
    """Report probability quality on held-out data without changing the model."""
    y, prob = np.asarray(y), np.asarray(prob)
    bins = []
    for left, right in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (prob >= left) & (prob < right if right < 1 else prob <= right)
        if mask.any():
            bins.append({'range': [float(left), float(right)], 'count': int(mask.sum()),
                         'mean_probability': float(prob[mask].mean()),
                         'observed_default_rate': float(y[mask].mean())})
    ece = sum(b['count'] * abs(b['mean_probability'] - b['observed_default_rate']) for b in bins) / len(y)
    return {'brier_score': float(brier_score_loss(y, prob)),
            'training_rate_baseline_brier': float(brier_score_loss(y, np.full(len(y), train_rate))),
            'expected_calibration_error': float(ece), 'bins': bins}

def group_audit(y, prob, threshold, demographics):
    """Aggregate post-selection test checks; demographics are never model inputs."""
    y, prob = np.asarray(y), np.asarray(prob)
    predicted = prob >= threshold
    definitions = {'sex': [('male_code_1', demographics.SEX == 1), ('female_code_2', demographics.SEX == 2)],
                   'age': [('under_35', demographics.AGE < 35), ('35_or_older', demographics.AGE >= 35)],
                   'education': [('graduate_code_1', demographics.EDUCATION == 1),
                                 ('university_code_2', demographics.EDUCATION == 2),
                                 ('high_school_code_3', demographics.EDUCATION == 3)]}
    output = {}
    for category, groups in definitions.items():
        output[category] = []
        for label, group in groups:
            mask = np.asarray(group)
            if mask.sum() < 100:
                continue
            tn, fp, fn, tp = confusion_matrix(y[mask], predicted[mask], labels=[0, 1]).ravel()
            output[category].append({'group': label, 'count': int(mask.sum()),
                                     'default_rate': float(y[mask].mean()),
                                     'recall': float(tp / (tp + fn)) if tp + fn else None,
                                     'false_positive_rate': float(fp / (fp + tn)) if fp + tn else None,
                                     'precision': float(tp / (tp + fp)) if tp + fp else None,
                                     'flag_rate': float(predicted[mask].mean())})
    return output

def save_demo_profiles(X_examples, model, threshold, destination):
    """Package illustrative validation rows; this does not affect model selection."""
    delays = X_examples[['PAY_0', 'PAY_2', 'PAY_3']].gt(0).sum(axis=1)
    usable = X_examples[RAW].notna().all(axis=1)
    usable &= X_examples[['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3']].gt(0).all(axis=1)
    usable &= X_examples[['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3']].gt(0).all(axis=1)
    probabilities = pd.Series(model.predict_proba(X_examples)[:, 1], index=X_examples.index)
    profiles = [
        ('steady', 'No reported delay', 'Three recent months without a reported repayment delay.', (delays == 0) & (probabilities < threshold)),
        ('one_delay', 'One delayed month', 'One of the three recent months has a repayment delay.', (delays == 1) & (probabilities >= threshold) & (probabilities < .3)),
        ('repeated_delays', 'Repeated delays', 'More than one recent month has a repayment delay.', (delays >= 2) & (probabilities >= .3)),
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(destination) as connection:
        connection.execute('DROP TABLE IF EXISTS demo_profiles')
        connection.execute('''CREATE TABLE demo_profiles (
            profile_id TEXT PRIMARY KEY, title TEXT NOT NULL, summary TEXT NOT NULL,
            features_json TEXT NOT NULL, display_order INTEGER NOT NULL
        )''')
        for order, (profile_id, title, summary, pattern) in enumerate(profiles, 1):
            matches = X_examples.loc[usable & pattern, RAW]
            if matches.empty:
                raise ValueError(f'No usable historical row for {profile_id}')
            row = matches.iloc[0]
            features = {name: float(row[name]) for name in RAW}
            connection.execute('INSERT INTO demo_profiles VALUES (?, ?, ?, ?, ?)',
                               (profile_id, title, summary, json.dumps(features), order))

def save_demo_records(X_test, destination):
    """Package anonymous held-out inputs for live demonstration, without labels."""
    usable = X_test[RAW].notna().all(axis=1)
    usable &= X_test.LIMIT_BAL.gt(0)
    usable &= X_test[['PAY_0', 'PAY_2', 'PAY_3']].apply(lambda col: col.between(-2, 8)).all(axis=1)
    usable &= X_test[['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3']].ge(0).all(axis=1)
    records = X_test.loc[usable, RAW].sample(frac=1, random_state=42)
    with sqlite3.connect(destination) as connection:
        connection.execute('DROP TABLE IF EXISTS demo_records')
        connection.execute('CREATE TABLE demo_records (sample_id TEXT PRIMARY KEY, features_json TEXT NOT NULL)')
        connection.executemany('INSERT INTO demo_records VALUES (?, ?)',
            ((f'S-{position:04d}', json.dumps({name: float(row[name]) for name in RAW}))
             for position, (_, row) in enumerate(records.iterrows(), 1)))
    return len(records)

def group_permutation_audit(model, X_val, y_val):
    """Measure validation PR-AUC loss when one related input group is shuffled."""
    groups = {'Repayment status': ['PAY_0', 'PAY_2', 'PAY_3'],
              'Bill amounts': ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3'],
              'Payment amounts': ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3'],
              'Credit limit': ['LIMIT_BAL']}
    baseline = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
    rng = np.random.default_rng(42)
    output = []
    for name, columns in groups.items():
        scores = []
        for _ in range(3):
            shuffled = X_val.copy()
            shuffled.loc[:, columns] = X_val[columns].to_numpy()[rng.permutation(len(X_val))]
            scores.append(average_precision_score(y_val, model.predict_proba(shuffled)[:, 1]))
        output.append({'group': name, 'pr_auc_drop': float(baseline - np.mean(scores))})
    return sorted(output, key=lambda item: item['pr_auc_drop'], reverse=True)

def threshold_sweep(y, prob, fp_cost, fn_cost):
    """Validation-only, visible one-percentage-point decision sweep."""
    rows = []
    for threshold in np.linspace(0, 1, 101):
        metrics = evaluate(y, prob, float(threshold), fp_cost, fn_cost)
        tn, fp = metrics['confusion_matrix'][0]
        fn, tp = metrics['confusion_matrix'][1]
        rows.append({'threshold': float(threshold), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
                     'precision': metrics['precision'], 'recall': metrics['recall'],
                     'false_positive_rate': float(fp / (fp + tn)) if fp + tn else 0.0,
                     'business_cost': metrics['business_cost'],
                     'cost_per_record': metrics['business_cost'] / len(y)})
    return rows

def bootstrap_intervals(y, prob, indices):
    """Paired stratified bootstrap intervals for ranking metrics."""
    y, prob = np.asarray(y), np.asarray(prob)
    pr, roc = [], []
    for sample in indices:
        pr.append(average_precision_score(y[sample], prob[sample]))
        roc.append(roc_auc_score(y[sample], prob[sample]))
    return {'pr_auc': [float(v) for v in np.percentile(pr, [2.5, 97.5])],
            'roc_auc': [float(v) for v in np.percentile(roc, [2.5, 97.5])]}

def baseline_costs(y, prob, threshold, fp_cost, fn_cost):
    policies = {'flag_nobody': evaluate(y, prob, 1.000001, fp_cost, fn_cost),
                'flag_everybody': evaluate(y, prob, 0.0, fp_cost, fn_cost),
                'standard_050': evaluate(y, prob, 0.5, fp_cost, fn_cost),
                'selected': evaluate(y, prob, threshold, fp_cost, fn_cost)}
    selected = policies['selected']['business_cost']
    return {name: {'cost': result['business_cost'],
                   'cost_per_record': result['business_cost'] / len(y),
                   'savings_vs_selected': result['business_cost'] - selected,
                   'savings_percent': 100 * (result['business_cost'] - selected) / result['business_cost'] if result['business_cost'] else 0.0,
                   'false_positives': result['false_positives'],
                   'false_negatives': result['false_negatives']}
            for name, result in policies.items()}

def sensitivity_analysis(y, prob, fp_cost):
    output = []
    for ratio in (1, 2, 3, 5, 10, 20):
        fn_cost = fp_cost * ratio
        threshold = optimize_threshold(y, prob, fp_cost, fn_cost)
        metrics = evaluate(y, prob, threshold, fp_cost, fn_cost)
        output.append({'fn_to_fp_ratio': ratio, 'threshold': threshold,
                       'business_cost': metrics['business_cost'],
                       'cost_per_record': metrics['business_cost'] / len(y),
                       'false_positives': metrics['false_positives'],
                       'false_negatives': metrics['false_negatives']})
    return output

def optimize_threshold(y, prob, fp_cost, fn_cost):
    """Search 0.00 to 1.00 in steps of 0.01; ties favor higher cutoff."""
    y,prob = np.asarray(y),np.asarray(prob)
    thresholds = np.linspace(0, 1, 101)
    order = np.argsort(prob)
    sorted_p, sorted_y = prob[order], y[order]
    positions = np.searchsorted(sorted_p, thresholds, side='left')
    positives_below = np.r_[0,np.cumsum(sorted_y)][positions]
    negatives_above = (len(y)-positions) - (sorted_y.sum()-positives_below)
    costs = negatives_above*fp_cost + positives_below*fn_cost
    best = np.flatnonzero(costs == costs.min())[-1]
    return float(thresholds[best])

def validation_pr_curves(labels, results):
    """Save actual validation precision-recall points for every candidate."""
    curves = {}
    for row in results:
        probabilities = row.get('prob', row.get('probability'))
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        curves[row['name']] = {'precision': precision.tolist(), 'recall': recall.tolist(),
                               'average_precision': float(average_precision_score(labels, probabilities))}
    return curves

def save_pr_plot(curves, destination, title, baseline_rate):
    """Render validation curves from measured points, without using test labels."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, values in curves.items():
        ax.plot(values['recall'], values['precision'], linewidth=1.5,
                label=f"{name} (AP {values['average_precision']:.3f})")
    ax.axhline(baseline_rate, color='#777777', linestyle='--', linewidth=1,
               label=f'Class prevalence ({baseline_rate:.3f})')
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Recall for default',
           ylabel='Precision for default', title=title)
    ax.grid(alpha=.2)
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)

def train_six_month(data_path, output_path, fp_cost, fn_cost):
    """Train one shared model for ID lookup and manual six-month inputs."""
    workbook = pd.read_excel(data_path, header=1, engine='xlrd')
    if set(workbook.columns) != set(SOURCE + ['ID', TARGET]) or workbook.ID.isna().any() or workbook.ID.duplicated().any():
        raise ValueError('Unexpected UCI workbook schema or duplicate IDs')
    y = pd.to_numeric(workbook[TARGET], errors='raise').astype(int)
    if not y.isin([0, 1]).all():
        raise ValueError('Target must contain only 0 and 1')
    X = workbook[SIX_RAW]
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=.25, stratify=y_tv, random_state=42)
    search_spaces = {
        'Logistic Regression': {'model__C': [.5, 1.]},
        'SVM': {'model__estimator__C': [.5, 1.]},
        'Decision Tree': {'model__max_depth': [5, 6]},
        'Random Forest': {'model__min_samples_leaf': [15, 25]},
        'Gradient Boosting': {'model__n_estimators': [120, 140]},
    }
    results = []
    for name, grid in search_spaces.items():
        search = GridSearchCV(make_six_month_pipeline(name), grid,
                              cv=StratifiedKFold(3, shuffle=True, random_state=42),
                              scoring='average_precision', n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        probability = model.predict_proba(X_val)[:, 1]
        threshold = optimize_threshold(y_val, probability, fp_cost, fn_cost)
        metrics = evaluate(y_val, probability, threshold, fp_cost, fn_cost)
        results.append({'name': name, 'model': model, 'probability': probability,
                        'threshold': threshold, 'metrics': metrics,
                        'cv_pr_auc': float(search.best_score_), 'best_params': search.best_params_})
        print('Six-month candidate:', name, 'CV PR-AUC', round(search.best_score_, 4),
              'validation PR-AUC', round(metrics['pr_auc'], 4), 'cost', metrics['business_cost'])
    selected = min(results, key=lambda row: (row['metrics']['business_cost'],
                                            -row['metrics']['pr_auc'], row['name']))
    test_probability = selected['model'].predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_probability, selected['threshold'], fp_cost, fn_cost)
    artifact = {
        'pipeline': selected['model'], 'model_name': selected['name'],
        'model_version': 'uci-6month-bills-payments-v1',
        'feature_names': SIX_RAW, 'engineered_features': SIX_ENGINEERED,
        'threshold': selected['threshold'], 'fp_cost': fp_cost, 'fn_cost': fn_cost,
        'validation_metrics': selected['metrics'], 'test_metrics': test_metrics,
        'test_at_050': evaluate(y_test, test_probability, .5, fp_cost, fn_cost),
        'validation_calibration': calibration_audit(y_val, selected['probability'], float(y_train.mean())),
        'test_calibration': calibration_audit(y_test, test_probability, float(y_train.mean())),
        'model_comparison': [{key: row[key] for key in ('name', 'threshold', 'metrics', 'cv_pr_auc', 'best_params')}
                             for row in results],
        'validation_pr_curves': validation_pr_curves(y_val, results),
        'split_sizes': {'train': len(X_train), 'validation': len(X_val), 'test': len(X_test)},
        'trained_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    save_pr_plot(artifact['validation_pr_curves'], ROOT / 'docs' / 'six_month_precision_recall.png',
                 'Six-month model comparison: validation precision–recall', float(y_val.mean()))
    metadata = {key: artifact[key] for key in ('model_name', 'model_version', 'feature_names',
                'engineered_features', 'threshold', 'fp_cost', 'fn_cost', 'validation_metrics',
                'test_metrics', 'test_at_050', 'validation_calibration', 'test_calibration',
                'model_comparison', 'split_sizes', 'trained_at_utc')}
    (output_path.parent / 'model_6month_metadata.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')
    db_path = output_path.parent / 'six_month_records.sqlite3'
    with sqlite3.connect(db_path) as connection:
        connection.execute('DROP TABLE IF EXISTS historical_records')
        connection.execute('CREATE TABLE historical_records (dataset_id INTEGER PRIMARY KEY, features_json TEXT NOT NULL)')
        connection.executemany('INSERT INTO historical_records VALUES (?, ?)',
            ((int(workbook.loc[index, 'ID']), json.dumps({key: float(row[key]) for key in SIX_RAW}))
             for index, row in X.iterrows()))
    build_employee_index(db_path, artifact)
    print('Six-month selected:', selected['name'], 'threshold:', selected['threshold'])
    print('Six-month validation:', json.dumps(selected['metrics']))
    print('Six-month untouched test:', json.dumps(test_metrics))
    print('Six-month test calibration:', json.dumps(artifact['test_calibration']))
    print('Six-month records:', len(X), 'saved to', db_path)
    print('Six-month artifact:', output_path)


def build_employee_index(db_path, artifact):
    """Score all historical rows once so the demo can sort all 30,000 records."""
    with sqlite3.connect(db_path) as connection:
        connection.execute('DROP TABLE IF EXISTS employee_case_index')
        connection.execute('''CREATE TABLE employee_case_index (
            dataset_id INTEGER PRIMARY KEY, probability REAL NOT NULL,
            flagged INTEGER NOT NULL, underpaid_months INTEGER NOT NULL,
            total_paid_inr REAL NOT NULL
        )''')
        cursor = connection.execute('SELECT dataset_id, features_json FROM historical_records ORDER BY dataset_id')
        while batch := cursor.fetchmany(1000):
            records = [json.loads(row[1]) for row in batch]
            frame = pd.DataFrame([{key: record[key] for key in SIX_RAW} for record in records])
            probabilities = artifact['pipeline'].predict_proba(frame)[:, 1]
            indexed = []
            for (dataset_id, _), record, probability in zip(batch, records, probabilities):
                underpaid = sum(record[f'BILL_AMT{i}'] > 0 and
                                record[f'PAY_AMT{i}'] < record[f'BILL_AMT{i}']
                                for i in range(1, 7))
                total_paid = sum(record[f'PAY_AMT{i}'] for i in range(1, 7)) * 2.81
                indexed.append((dataset_id, float(probability),
                                int(probability >= artifact['threshold']),
                                underpaid, round(total_paid, 2)))
            connection.executemany('INSERT INTO employee_case_index VALUES (?, ?, ?, ?, ?)', indexed)
        connection.execute('CREATE INDEX employee_risk_desc ON employee_case_index(probability DESC)')
        connection.execute('CREATE INDEX employee_risk_asc ON employee_case_index(probability ASC)')
        connection.execute('CREATE INDEX employee_underpaid ON employee_case_index(underpaid_months DESC)')
        connection.execute('CREATE INDEX employee_paid ON employee_case_index(total_paid_inr DESC)')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'default of credit card clients.xls')
    p.add_argument('--output',type=Path,default=ROOT/'model.pkl')
    p.add_argument('--fp-cost',type=float,default=2000)
    p.add_argument('--fn-cost',type=float,default=20000)
    p.add_argument('--six-month', action='store_true', help='Train the shared six-month ID/manual model')
    p.add_argument('--build-employee-index', action='store_true',
                   help='Refresh sorted case index from the saved six-month model; does not retrain')
    args=p.parse_args()
    if args.build_employee_index:
        artifact = joblib.load(ROOT / 'model_6month.pkl')
        db_path = ROOT / 'six_month_records.sqlite3'
        if not db_path.is_file(): p.error('six_month_records.sqlite3 is missing')
        build_employee_index(db_path, artifact)
        with sqlite3.connect(db_path) as connection:
            print('Indexed historical cases:', connection.execute(
                'SELECT COUNT(*) FROM employee_case_index').fetchone()[0])
        return
    if not np.isfinite([args.fp_cost,args.fn_cost]).all() or min(args.fp_cost,args.fn_cost)<=0: p.error('Costs must be finite and positive')
    if args.six_month:
        destination = ROOT / 'model_6month.pkl' if args.output == ROOT / 'model.pkl' else args.output
        train_six_month(args.data, destination, args.fp_cost, args.fn_cost)
        return
    X,y=load_data(args.data)
    X_tv,X_test,y_tv,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    X_train,X_val,y_train,y_val=train_test_split(X_tv,y_tv,test_size=.25,stratify=y_tv,random_state=42)
    print(f'Rows train={len(y_train)} validation={len(y_val)} test={len(y_test)}; default rate={y.mean():.4f}')
    print(f'Illustrative cost matrix [[TN,FP],[FN,TP]] = [[0,{args.fp_cost:g}],[{args.fn_cost:g},0]]')
    results=[]
    rng = np.random.default_rng(42)
    val_labels = y_val.to_numpy()
    positive = np.flatnonzero(val_labels == 1)
    negative = np.flatnonzero(val_labels == 0)
    bootstrap_indices = [np.r_[rng.choice(positive, len(positive), replace=True),
                               rng.choice(negative, len(negative), replace=True)]
                         for _ in range(500)]
    baseline=np.zeros(len(y_val))
    baseline_metrics=evaluate(y_val,baseline,.5,args.fp_cost,args.fn_cost)
    print('Majority baseline validation:',json.dumps(baseline_metrics))
    for name in ('Logistic Regression','SVM','Decision Tree','Random Forest','Gradient Boosting'):
        search_spaces={
            'Logistic Regression': {'model__C':[0.5,1.0]},
            'SVM': {'model__estimator__C':[0.5,1.0]},
            'Decision Tree': {'model__max_depth':[5,6]},
            'Random Forest': {'model__min_samples_leaf':[15,25]},
            'Gradient Boosting': {'model__n_estimators':[120,140]},
        }
        search=GridSearchCV(make_pipeline(name),search_spaces[name],
                            cv=StratifiedKFold(3,shuffle=True,random_state=42),
                            scoring='average_precision',n_jobs=1,refit=True)
        search.fit(X_train,y_train)
        model=search.best_estimator_
        cv_mean=float(search.best_score_)
        prob=model.predict_proba(X_val)[:,1]
        threshold=optimize_threshold(y_val,prob,args.fp_cost,args.fn_cost)
        m=evaluate(y_val,prob,threshold,args.fp_cost,args.fn_cost)
        intervals = bootstrap_intervals(y_val, prob, bootstrap_indices)
        results.append({'name':name,'model':model,'prob':prob,'threshold':threshold,'metrics':m,'cv_pr_auc_mean':cv_mean,'best_params':search.best_params_,'at_050':evaluate(y_val,prob,.5,args.fp_cost,args.fn_cost),'confidence_intervals':intervals})
        print(f'{name:20} CV PR-AUC={cv_mean:.4f} params={search.best_params_} val PR-AUC={m["pr_auc"]:.4f} ROC-AUC={m["roc_auc"]:.4f} accuracy@0.50={results[-1]["at_050"]["accuracy"]:.4f} accuracy@cost={m["accuracy"]:.4f} precision={m["precision"]:.4f} recall={m["recall"]:.4f} F1={m["f1"]:.4f} FP={m["false_positives"]} FN={m["false_negatives"]} cost={m["business_cost"]:,.0f} threshold={threshold:.5f}')
    selected=min(results,key=lambda r:(r['metrics']['business_cost'],-r['metrics']['pr_auc'],r['name']))
    comparison_target = max((r for r in results if r['name'] != selected['name']),
                            key=lambda r:r['metrics']['pr_auc'])
    paired_pr_differences = []
    for sample in bootstrap_indices:
        paired_pr_differences.append(average_precision_score(val_labels[sample], selected['prob'][sample]) -
                                     average_precision_score(val_labels[sample], comparison_target['prob'][sample]))
    model_difference = {'compared_with': comparison_target['name'],
                        'selected_minus_best_pr_auc_ci': [float(v) for v in np.percentile(paired_pr_differences, [2.5, 97.5])],
                        'note': 'An interval containing zero does not establish a ranking difference; model selection uses assumed validation cost.'}
    importance = group_permutation_audit(selected['model'], X_val, y_val)
    sweep = threshold_sweep(y_val, selected['prob'], args.fp_cost, args.fn_cost)
    validation_baselines = baseline_costs(y_val, selected['prob'], selected['threshold'], args.fp_cost, args.fn_cost)
    sensitivity = sensitivity_analysis(y_val, selected['prob'], args.fp_cost)
    validation_calibration = calibration_audit(y_val, selected['prob'], float(y_train.mean()))
    test_prob=selected['model'].predict_proba(X_test)[:,1]
    test_metrics=evaluate(y_test,test_prob,selected['threshold'],args.fp_cost,args.fn_cost)
    test_at_050=evaluate(y_test,test_prob,.5,args.fp_cost,args.fn_cost)
    source = pd.read_excel(args.data, header=1, engine='xlrd')
    audit = source.loc[X_test.index, ['SEX', 'AGE', 'EDUCATION']]
    calibration = calibration_audit(y_test, test_prob, float(y_train.mean()))
    group_results = group_audit(y_test, test_prob, selected['threshold'], audit)
    artifact={'pipeline':selected['model'],'model_name':selected['name'],'feature_names':RAW,'engineered_features':ENGINEERED,'threshold':selected['threshold'],'fp_cost':args.fp_cost,'fn_cost':args.fn_cost,'validation_labels':y_val.to_numpy(),'validation_probabilities':selected['prob'],'validation_metrics':selected['metrics'],'validation_at_050':selected['at_050'],'test_metrics':test_metrics,'test_at_050':test_at_050,'baseline_validation_metrics':baseline_metrics,'model_comparison':[{k:r[k] for k in ('name','threshold','metrics','cv_pr_auc_mean','best_params','at_050','confidence_intervals')} for r in results],'validation_pr_curves':validation_pr_curves(y_val,results),'split_sizes':{'train':len(y_train),'validation':len(y_val),'test':len(y_test)},'random_state':42,'calibration_audit':calibration,'validation_calibration_audit':validation_calibration,'group_audit':group_results,'feature_group_importance':importance,'threshold_sweep':sweep,'validation_baselines':validation_baselines,'sensitivity_analysis':sensitivity,'model_difference':model_difference,'model_version':'uci-3month-v3','trained_at_utc':datetime.now(timezone.utc).isoformat(),'target_rate':float(y.mean()),'dataset_rows':len(y)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(artifact,args.output)
    save_pr_plot(artifact['validation_pr_curves'], ROOT / 'docs' / 'precision_recall.png',
                 'Repayment-history model comparison: validation precision–recall', float(y_val.mean()))
    metadata = {key: artifact[key] for key in ('model_name','model_version','trained_at_utc','threshold','fp_cost','fn_cost','split_sizes','dataset_rows','target_rate','feature_names','validation_metrics','test_metrics','validation_baselines','sensitivity_analysis','model_difference')}
    (args.output.parent / 'model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save_demo_profiles(X_val, selected['model'], selected['threshold'], args.output.parent / 'demo_profiles.sqlite3')
    count = save_demo_records(X_test, args.output.parent / 'demo_profiles.sqlite3')
    print('Selected:',selected['name'],'validation threshold:',selected['threshold'])
    print('Validation at 0.50:',json.dumps(selected['at_050']))
    print('Validation optimized:',json.dumps(selected['metrics']))
    print('Untouched test at 0.50:',json.dumps(test_at_050))
    print('Untouched test at cost threshold:',json.dumps(test_metrics))
    print('Test probability calibration:',json.dumps(calibration))
    print('Test group audit (aggregate, not model inputs):',json.dumps(group_results))
    print('Validation group permutation importance:',json.dumps(importance))
    print('Saved:',args.output)
    print('Saved anonymous demo profiles:', args.output.parent / 'demo_profiles.sqlite3')
    print('Saved held-out anonymous demo records:', count)
if __name__=='__main__':
    import sys
    sys.modules['train_model'] = sys.modules['__main__']
    FeatureBuilder.__module__ = 'train_model'
    SixMonthFeatureBuilder.__module__ = 'train_model'
    main()
