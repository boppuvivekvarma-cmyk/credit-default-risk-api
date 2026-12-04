"""Four-page decision-support demonstration for a bank credit officer."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.cost import best_threshold, counts, expected_loss, threshold_table, zone
from src.data_prep import MODEL_COLUMNS, clean_data
from src.reasons import explain_customer
from src.settings import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, MODEL_FILE

st.set_page_config(page_title='Credit Risk Review', layout='wide')
if not MODEL_FILE.is_file():
    st.error('Trained model is missing. Run: python -m src.train')
    st.stop()
saved = joblib.load(MODEL_FILE)
model, threshold = saved['model'], saved['threshold']
labels, probabilities = saved['validation_labels'], saved['validation_probabilities']


def score(frame):
    """Use the same saved pipeline for one record or a batch."""
    return model.predict_proba(frame[MODEL_COLUMNS])[:, 1]


def show_overview(low_threshold):
    """Summarize measured model results and review workload."""
    st.title('Credit risk review')
    st.caption('A decision-support workspace for reviewing credit-card default risk.')
    st.subheader('Portfolio at a glance')
    a, b, c = st.columns(3)
    a.metric('Historical records', f"{saved['rows']:,}")
    b.metric('Observed default rate', f"{saved['default_rate']:.1%}")
    c.metric('Cost-based threshold', f'{threshold:.0%}')
    st.caption(f'Provisional approval below {low_threshold:.0%}; manual review below {threshold:.0%}; reject at or above it.')
    show_test_results()
    st.subheader('Model comparison')
    st.caption('Validation results at the standard 0.50 threshold. The final model was selected by ROC-AUC.')
    st.dataframe(saved['comparison'], hide_index=True, width='stretch')
    workloads = pd.Series(zone(probabilities, low_threshold, threshold)).value_counts()
    st.subheader('Review workload')
    st.caption('Counts are measured on the saved validation set and change with the approval threshold in the sidebar.')
    st.dataframe(workloads.rename_axis('Provisional zone').reset_index(name='Records'),
                 hide_index=True, width='stretch')


def show_test_results():
    """Present the final held-out results in plain view."""
    result = saved['test']
    st.subheader('Held-out test results')
    a, b, c = st.columns(3)
    a.metric('Accuracy', f"{result['accuracy']:.1%}")
    b.metric('Default recall', f"{result['recall']:.1%}")
    c.metric('PR-AUC', f"{result['pr_auc']:.3f}")
    st.caption('Accuracy is lower here because the cost-based threshold catches more defaults and raises more false alarms.')
    st.write(f"False alarms: **{result['false_positive']:,}** · Missed defaults: **{result['false_negative']:,}**")
    st.write(f"Assumed cost: **{result['total_cost']:,} units** · At 0.50: **{result['cost_at_050']:,} units**")
    st.caption(f"Estimated reduction under the assumed costs: {result['savings_vs_cost_at_050']:,} units.")


def customer_inputs():
    """Collect only the 19 fields used by the final model."""
    values = {'LIMIT_BAL': st.number_input('Credit limit (Taiwan dollars)', min_value=1.0, value=None)}
    st.caption('Month 1 is most recent. Enter six months of statements from the same customer.')
    st.info('Repayment code: -2 or -1 means no delay, 0 means current, and a positive number is months delayed.')
    for month in range(1, 7):
        columns = st.columns(3)
        values[f'PAY_{month}'] = columns[0].selectbox(f'Month {month} repayment code', list(range(-2, 9)), index=None)
        values[f'BILL_AMT{month}'] = columns[1].number_input(f'Month {month} bill', value=None)
        values[f'PAY_AMT{month}'] = columns[2].number_input(f'Month {month} paid', min_value=0.0, value=None)
    return values


def show_single(low_threshold):
    """Score one entered record and explain the two assumed costs."""
    st.title('Single customer')
    st.caption('Enter a customer record to estimate next-month default risk. No record is saved.')
    with st.form('customer'):
        customer = customer_inputs()
        submitted = st.form_submit_button('Check default risk')
    if not submitted:
        return
    if any(value is None for value in customer.values()):
        st.warning('Enter the credit limit and all six months of bills, payments, and repayment codes.')
        return
    show_customer_result(customer, low_threshold)


def show_customer_result(customer, low_threshold):
    """Display one prediction with human-review and explanation caveats."""
    probability = float(score(pd.DataFrame([customer]))[0])
    decision = zone([probability], low_threshold, threshold)[0]
    st.subheader('Review result')
    a, b = st.columns(2)
    a.metric('Next-month default probability', f'{probability:.1%}')
    b.metric('Provisional decision', decision)
    st.caption('A credit officer makes the final lending decision.')
    st.write(f'Estimated loss if approved: **{expected_loss(probability, customer["LIMIT_BAL"]):,.0f} TWD** (simplified).')
    st.write(f'Assumed cost if approved: {probability * COST_FALSE_NEGATIVE:,.0f} units; '
             f'if rejected: {(1 - probability) * COST_FALSE_POSITIVE:,.0f} units.')
    st.subheader('What influenced the risk estimate')
    st.caption('These approximate factors come from a separate Logistic Regression explanation model.')
    reasons = explain_customer(saved['explainer'], customer)
    for reason in reasons:
        st.write('•', reason)
    if not reasons:
        st.write('No feature raised the explanation model score above its baseline.')
    st.caption('These are associations in the explanation model, not causes or Random Forest feature attributions.')


def show_batch(low_threshold):
    """Validate, score, and download an uploaded CSV without saving it."""
    st.title('Batch scoring')
    st.warning('Educational demo: upload anonymized sample data only, not real customer records.')
    upload = st.file_uploader('Upload a CSV with the required six-month columns', type='csv')
    st.caption('Required: LIMIT_BAL, PAY_0 or PAY_1, PAY_2–6, BILL_AMT1–6, PAY_AMT1–6.')
    if upload is None:
        return
    try:
        data = clean_data(pd.read_csv(upload), require_target=False)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        st.error(f'CSV could not be scored: {error}')
        return
    if data.empty:
        st.error('The uploaded CSV has no customer rows.')
        return
    display_batch_results(data, low_threshold)


def display_batch_results(data, low_threshold):
    """Show scored rows, expected loss, workload, and CSV download."""
    data['default_probability'] = score(data)
    data['review_zone'] = zone(data['default_probability'], low_threshold, threshold)
    data['expected_loss'] = expected_loss(data['default_probability'], data['LIMIT_BAL'])
    st.metric('Portfolio expected loss (simplified TWD)', f"{data['expected_loss'].sum():,.0f}")
    st.subheader('Highest estimated losses')
    st.dataframe(data.nlargest(10, 'expected_loss'), hide_index=True, width='stretch')
    st.write('Zone workload:', data['review_zone'].value_counts().to_dict())
    st.download_button('Download scored CSV', data.to_csv(index=False), 'scored_customers.csv', 'text/csv')


def show_simulator():
    """Recalculate validation errors and costs under changed assumptions."""
    st.title('Cost simulator')
    st.caption('Move the sliders to see measured tradeoffs on the saved validation set. Amounts are assumed cost units.')
    false_positive_cost = st.slider('Cost of a false alarm', 1000, 100000, COST_FALSE_POSITIVE, 1000)
    false_negative_cost = st.slider('Cost of a missed default', 1000, 200000, COST_FALSE_NEGATIVE, 1000)
    table = threshold_table(labels, probabilities, false_positive_cost, false_negative_cost)
    optimal = best_threshold(table)
    chosen = st.slider('Review threshold', 0.01, 0.99, float(threshold), 0.01)
    measured = counts(labels, probabilities, chosen)
    cost = measured['false_positive'] * false_positive_cost + measured['false_negative'] * false_negative_cost
    a, b, c = st.columns(3)
    a.metric('Assumed total cost', f'{cost:,.0f}')
    b.metric('Missed defaults', measured['false_negative'])
    c.metric('False alarms', measured['false_positive'])
    st.write(f'Validation approval rate: **{(probabilities < chosen).mean():.1%}** · '
             f'Lowest-cost threshold under these assumptions: **{optimal:.0%}**')
    show_cost_chart(table, optimal, chosen)
    st.caption('Cost matrix: TN=0, TP=0, FP=the false-alarm slider, FN=the missed-default slider.')


def show_cost_chart(table, optimal, chosen):
    """Mark the least-cost and currently selected validation thresholds."""
    figure, axis = plt.subplots(figsize=(7, 3))
    axis.plot(table['threshold'], table['total_cost'], label='Assumed validation cost')
    axis.axvline(optimal, color='green', linestyle='--', label=f'Lowest cost: {optimal:.0%}')
    axis.axvline(chosen, color='orange', linestyle=':', label=f'Current: {chosen:.0%}')
    axis.set(xlabel='Review threshold', ylabel='Assumed cost units')
    axis.legend(); figure.tight_layout()
    st.pyplot(figure); plt.close(figure)


page = st.sidebar.radio('Page', ['Overview', 'Single Customer', 'Batch Scoring', 'Cost Simulator'])
low = st.sidebar.slider('Low threshold for provisional approval', 0.0, float(threshold),
                        float(round(threshold / 2, 2)), 0.01)
if page == 'Overview':
    show_overview(low)
elif page == 'Single Customer':
    show_single(low)
elif page == 'Batch Scoring':
    show_batch(low)
else:
    show_simulator()
st.divider()
st.caption('Decision-support tool. Costs are assumptions. Final lending decisions require human approval.')
