"""Compare three classifiers, then save one cost-sensitive model."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.cost import best_threshold, counts, sensitivity_table, threshold_table, total_cost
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
    return fitted, probabilities, pd.DataFrame(rows)


def choose_model(comparison):
    """Prefer the simpler logistic model when its AUC is within 0.01."""
    scores = comparison.iloc[:3].set_index('model')['roc_auc']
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
    plt.xlabel('False-alarm rate'); plt.ylabel('Default recall')
    plt.title('Validation ROC curves'); plt.legend(); plt.tight_layout()
    plt.savefig(REPORT_DIR / 'roc_curves.png', dpi=140); plt.close()


def save_cost_plots(table, sensitivity, selected_threshold):
    """Plot validation errors, cost, and cost-ratio sensitivity."""
    for columns, title, filename in [
        (['false_negative', 'false_positive'], 'Missed defaults and false alarms', 'threshold_errors.png'),
        (['total_cost'], 'Assumed total cost', 'threshold_cost.png')]:
        ax = table.plot(x='threshold', y=columns, figsize=(7, 4), title=title)
        ax.axvline(selected_threshold, color='black', linestyle='--', label='Selected threshold')
        ax.legend(); ax.figure.tight_layout()
        ax.figure.savefig(REPORT_DIR / filename, dpi=140); plt.close(ax.figure)
    ax = sensitivity.plot(x='FN_to_FP_ratio', y='best_threshold', marker='o', legend=False)
    ax.set_ylabel('Best validation threshold'); ax.figure.tight_layout()
    ax.figure.savefig(REPORT_DIR / 'cost_sensitivity.png', dpi=140); plt.close(ax.figure)


def test_summary(labels, probabilities, threshold):
    """Evaluate the untouched test set once after selection."""
    result = counts(labels, probabilities, threshold)
    result['threshold'] = threshold
    result['roc_auc'] = roc_auc_score(labels, probabilities)
    result['pr_auc'] = average_precision_score(labels, probabilities)
    result['accuracy'] = accuracy_score(labels, probabilities >= threshold)
    result['precision'] = precision_score(labels, probabilities >= threshold, zero_division=0)
    result['recall'] = recall_score(labels, probabilities >= threshold, zero_division=0)
    result['f1'] = f1_score(labels, probabilities >= threshold, zero_division=0)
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
    table.to_csv(REPORT_DIR / 'threshold_table.csv', index=False)
    threshold = best_threshold(table)
    sensitivity = sensitivity_table(labels, probabilities[selected])
    sensitivity.to_csv(REPORT_DIR / 'cost_sensitivity.csv', index=False)
    save_roc_plot(labels, probabilities); save_cost_plots(table, sensitivity, threshold)
    return threshold, sensitivity


def save_selected_model(data, fitted, probabilities, comparison, labels, selected, threshold, test):
    """Evaluate the fixed choice on test and store one prediction bundle."""
    test_probabilities = fitted[selected].predict_proba(test[MODEL_COLUMNS])[:, 1]
    final_test = test_summary(test['default'], test_probabilities, threshold)
    artifact = {'model': fitted[selected], 'explainer': fitted['Logistic Regression'],
                'model_name': selected, 'feature_columns': FEATURE_COLUMNS,
                'input_columns': MODEL_COLUMNS, 'threshold': threshold, 'validation_labels': labels,
                'validation_probabilities': probabilities[selected], 'comparison': comparison,
                'test': final_test, 'rows': len(data), 'default_rate': data['default'].mean(),
                'cost_fp': COST_FALSE_POSITIVE, 'cost_fn': COST_FALSE_NEGATIVE}
    joblib.dump(artifact, MODEL_FILE)
    print('\nSelected threshold:', threshold, '\nTest result:', final_test)


def main():
    """Run reproducible training and print the measured results."""
    data = load_data()
    train, validation, test = split_data(data)
    REPORT_DIR.mkdir(exist_ok=True); MODEL_FILE.parent.mkdir(exist_ok=True)
    fitted, probabilities, comparison = compare_models(train, validation)
    selected, reason = choose_model(comparison)
    labels = validation['default'].to_numpy()
    threshold, sensitivity = save_validation_reports(comparison, labels, probabilities, selected)
    print(f'\nSelected {selected}: {reason}')
    save_selected_model(data, fitted, probabilities, comparison, labels, selected, threshold, test)
    print('\nCost sensitivity:\n', sensitivity.to_string(index=False))
    print('Saved one final model:', MODEL_FILE)


if __name__ == '__main__':
    main()
