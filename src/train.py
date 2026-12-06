"""Compare three classifiers, then save one cost-sensitive model."""
import joblib
import matplotlib
matplotlib.use('Agg')  # Report plots are files; Windows must not open a Tk window.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.cost import (best_threshold, bootstrap_thresholds, counts, sensitivity_table,
                      threshold_table, total_cost)
from src.data_prep import MODEL_COLUMNS, load_data, split_data
from src.features import FEATURE_COLUMNS, add_features
from src.settings import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, MODEL_FILE, REPORT_DIR, SEED


def candidates():
    """Return three fixed, reproducible classifier settings."""
    return {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=SEED),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=180, max_depth=10,
                                                min_samples_leaf=20, n_jobs=-1, random_state=SEED),
    }


def make_pipeline(classifier):
    """Keep feature creation and scaling identical at training and inference."""
    # Scaling is fitted inside this pipeline on training rows only, preventing leakage.
    return Pipeline([('features', FunctionTransformer(add_features, validate=False)),
                     ('scaler', StandardScaler()), ('classifier', classifier)])


def metric_row(name, labels, probabilities):
    """Measure one model or baseline at the standard 0.50 rule."""
    predictions = probabilities >= .5
    return {'model': name, 'roc_auc': roc_auc_score(labels, probabilities),
            'pr_auc': average_precision_score(labels, probabilities),
            'brier': brier_score_loss(labels, probabilities),
            'cost_at_050': total_cost(labels, probabilities, .5),
            'accuracy': accuracy_score(labels, predictions),
            'precision': precision_score(labels, predictions, zero_division=0),
            'recall': recall_score(labels, predictions, zero_division=0),
            'f1': f1_score(labels, predictions, zero_division=0)}


def compare_models(train, validation):
    """Fit candidates only on training rows and compare on validation."""
    fitted, probabilities, rows = {}, {}, []
    for name, classifier in candidates().items():
        model = make_pipeline(classifier)
        model.fit(train[MODEL_COLUMNS], train['default'])
        values = model.predict_proba(validation[MODEL_COLUMNS])[:, 1]
        fitted[name], probabilities[name] = model, values
        rows.append(metric_row(name, validation['default'], values))
    labels = validation['default'].to_numpy()
    rows.append(metric_row('Predict nobody defaults', labels, labels * 0.0))
    rows.append(metric_row('Predict everyone defaults', labels, labels * 0.0 + 1))
    rule = (validation['PAY_1'] >= 2).astype(float).to_numpy()
    rows.append(metric_row('Rule: PAY_1 >= 2', labels, rule))
    return fitted, probabilities, pd.DataFrame(rows)


def choose_model(comparison):
    """Prefer the simpler logistic model when its AUC is within 0.01."""
    scores = comparison[comparison['model'].isin(candidates())].set_index('model')['roc_auc']
    best_name = scores.idxmax()
    if scores['Logistic Regression'] >= scores.max() - .01:
        return 'Logistic Regression', 'Its validation ROC-AUC is within 0.01 of the best.'
    return best_name, 'It has the highest validation ROC-AUC by more than 0.01.'


def save_roc_plot(labels, probabilities):
    """Draw one validation ROC curve for all candidate models."""
    plt.figure(figsize=(7, 5))
    for name, values in probabilities.items():
        false_alarm_rate, recall, _ = roc_curve(labels, values)
        plt.plot(false_alarm_rate, recall, label=name)
    plt.plot([0, 1], [0, 1], '--', color='gray', label='Random ranking')
    plt.xlabel('False-alarm rate')
    plt.ylabel('Default recall')
    plt.title('Validation ROC curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'roc_curves.png', dpi=140)
    plt.close()


def save_pr_plot(labels, probabilities):
    """Save validation precision–recall curves and the prevalence baseline."""
    plt.figure(figsize=(7, 5))
    for name, values in probabilities.items():
        precision, recall, _ = precision_recall_curve(labels, values)
        plt.plot(recall, precision, label=f'{name} (AP {average_precision_score(labels, values):.3f})')
    plt.axhline(pd.Series(labels).mean(), linestyle='--', color='gray', label='Default prevalence')
    plt.xlabel('Default recall')
    plt.ylabel('Precision')
    plt.title('Validation precision–recall curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'precision_recall_curves.png', dpi=140)
    plt.close()


def save_calibration_report(labels, probabilities):
    """Report whether selected validation probabilities match observed rates."""
    observed, predicted = calibration_curve(labels, probabilities, n_bins=10, strategy='quantile')
    table = pd.DataFrame({'mean_predicted': predicted, 'observed_default_rate': observed})
    table.to_csv(REPORT_DIR / 'calibration.csv', index=False)
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    plt.plot(predicted, observed, 'o-', label='Selected model')
    plt.xlabel('Mean predicted probability')
    plt.ylabel('Observed default rate')
    plt.title('Validation calibration')
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / 'calibration.png', dpi=140)
    plt.close()
    return brier_score_loss(labels, probabilities)


def save_cost_ranking(labels, probabilities):
    """Compare candidate models at each model's cheapest validation cutoff."""
    rows = []
    for name, values in probabilities.items():
        table = threshold_table(labels, values)
        threshold = best_threshold(table)
        result = counts(labels, values, threshold)
        rows.append({'model': name, 'best_threshold': threshold,
                     'false_alarms': result['false_positive'], 'missed_defaults': result['false_negative'],
                     'minimum_validation_cost': int(table['total_cost'].min())})
    ranking = pd.DataFrame(rows).sort_values('minimum_validation_cost')
    ranking.to_csv(REPORT_DIR / 'model_cost_comparison.csv', index=False)
    print('\nValidation cost ranking:\n', ranking.to_string(index=False))


def save_cost_plots(table, sensitivity, selected_threshold):
    """Plot validation errors, cost, and cost-ratio sensitivity."""
    for columns, title, filename in [
        (['false_negative', 'false_positive'], 'Missed defaults and false alarms', 'threshold_errors.png'),
        (['total_cost'], 'Assumed total cost', 'threshold_cost.png')]:
        ax = table.plot(x='threshold', y=columns, figsize=(7, 4), title=title)
        ax.axvline(selected_threshold, color='black', linestyle='--', label='Selected threshold')
        ax.legend()
        ax.figure.tight_layout()
        ax.figure.savefig(REPORT_DIR / filename, dpi=140)
        plt.close(ax.figure)
    ax = sensitivity.plot(x='FN_to_FP_ratio', y='best_threshold', marker='o', legend=False)
    ax.set_ylabel('Best validation threshold')
    ax.figure.tight_layout()
    ax.figure.savefig(REPORT_DIR / 'cost_sensitivity.png', dpi=140)
    plt.close(ax.figure)


def test_summary(labels, probabilities, threshold):
    """Evaluate the untouched test set once after selection."""
    result = counts(labels, probabilities, threshold)
    predictions = probabilities >= threshold
    result['threshold'] = threshold
    result['roc_auc'] = roc_auc_score(labels, probabilities)
    result['pr_auc'] = average_precision_score(labels, probabilities)
    result['brier'] = brier_score_loss(labels, probabilities)
    result['accuracy'] = accuracy_score(labels, predictions)
    result['precision'] = precision_score(labels, predictions, zero_division=0)
    result['recall'] = recall_score(labels, predictions, zero_division=0)
    result['f1'] = f1_score(labels, predictions, zero_division=0)
    result['total_cost'] = total_cost(labels, probabilities, threshold)
    result['cost_at_050'] = total_cost(labels, probabilities, .5)
    result['cost_approve_everyone'] = total_cost(labels, probabilities, 1.0)
    result['cost_reject_everyone'] = total_cost(labels, probabilities, 0.0)
    for name in ('cost_at_050', 'cost_approve_everyone', 'cost_reject_everyone'):
        result['savings_vs_' + name] = result[name] - result['total_cost']
    return result


def save_validation_reports(comparison, labels, probabilities, selected):
    """Save comparison, threshold, sensitivity tables, and plots."""
    comparison.to_csv(REPORT_DIR / 'model_comparison.csv', index=False)
    print('\nValidation comparison at threshold 0.50:\n', comparison.to_string(index=False))
    table = threshold_table(labels, probabilities[selected])
    save_cost_ranking(labels, probabilities)
    table.to_csv(REPORT_DIR / 'threshold_table.csv', index=False)
    threshold = best_threshold(table)
    # A validation sample can shift the cheapest cutoff, so report its range.
    bootstrap_range = bootstrap_thresholds(labels, probabilities[selected])
    theoretical = COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)
    pd.DataFrame([{'theoretical_cutoff': theoretical, 'validation_minimum': threshold,
                   'bootstrap_5th': bootstrap_range[0], 'bootstrap_median': bootstrap_range[1],
                   'bootstrap_95th': bootstrap_range[2],
                   'assumed_false_alarm_cost': COST_FALSE_POSITIVE,
                   'assumed_missed_default_cost': COST_FALSE_NEGATIVE}]).to_csv(
                       REPORT_DIR / 'threshold_summary.csv', index=False)
    print(f'Theoretical break-even cutoff: {theoretical:.4f}; validation minimum: {threshold:.2f}')
    print(f'Bootstrap best cutoff: {threshold:.2f}; typical range {bootstrap_range[0]:.2f} to {bootstrap_range[2]:.2f}')
    sensitivity = sensitivity_table(labels, probabilities[selected])
    sensitivity.to_csv(REPORT_DIR / 'cost_sensitivity.csv', index=False)
    save_roc_plot(labels, probabilities)
    save_pr_plot(labels, probabilities)
    brier = save_calibration_report(labels, probabilities[selected])
    print(f'Selected-model validation Brier score: {brier:.4f} (lower is better)')
    save_cost_plots(table, sensitivity, threshold)
    return threshold, sensitivity, bootstrap_range


def save_selected_model(artifact):
    """Save the fixed predictive model and its evaluation metadata."""
    joblib.dump(artifact, MODEL_FILE)


def main():
    """Run reproducible training and print the measured results."""
    data = load_data()
    train, validation, test = split_data(data)
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    fitted, probabilities, comparison = compare_models(train, validation)
    selected, reason = choose_model(comparison)
    labels = validation['default'].to_numpy()
    threshold, sensitivity, bootstrap_range = save_validation_reports(comparison, labels, probabilities, selected)
    print(f'\nSelected {selected}: {reason}')
    test_probabilities = fitted[selected].predict_proba(test[MODEL_COLUMNS])[:, 1]
    final_test = test_summary(test['default'], test_probabilities, threshold)
    artifact = {'model': fitted[selected], 'explainer': fitted['Logistic Regression'],
                'model_name': selected, 'feature_columns': FEATURE_COLUMNS,
                'input_columns': MODEL_COLUMNS, 'threshold': threshold, 'validation_labels': labels,
                'validation_probabilities': probabilities[selected], 'comparison': comparison,
                'test': final_test, 'rows': len(data), 'default_rate': data['default'].mean(),
                'cost_fp': COST_FALSE_POSITIVE, 'cost_fn': COST_FALSE_NEGATIVE,
                'bootstrap_range': bootstrap_range}
    save_selected_model(artifact)
    print('\nSelected threshold:', threshold, '\nTest result:', final_test)
    print('\nCost sensitivity:\n', sensitivity.to_string(index=False))
    print('Saved one final model:', MODEL_FILE)


if __name__ == '__main__':
    main()
