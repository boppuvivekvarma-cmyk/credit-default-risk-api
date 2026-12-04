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
    """Offer the officer a clear path into the three review tasks."""
    st.title('Credit review workspace')
    st.write('Review one account, assess a prepared file, or explore the review policy.')
    st.info('This is a training demonstration using historical Taiwan credit-card data. Use anonymized records only.')
    st.subheader('Start a review')
    single, batch, policy = st.columns(3)
    with single:
        st.markdown('**Review one account**')
        st.write('Enter six months of account history when a prepared file is unavailable.')
        st.button('Open account review', on_click=go_to, args=('Review one account',))
    with batch:
        st.markdown('**Review a file**')
        st.write('Upload an anonymized CSV and download the ranked results.')
        st.button('Open file review', on_click=go_to, args=('Review a file',))
    with policy:
        st.markdown('**Check the review rule**')
        st.write('See how assumed error costs change the review threshold.')
        st.button('Open cost review', on_click=go_to, args=('Review policy',))
    workloads = pd.Series(zone(probabilities, low_threshold, threshold)).value_counts()
    st.subheader('Illustrative review workload')
    st.caption('Historical evaluation records only. These counts are not a live bank queue.')
    st.dataframe(workloads.rename_axis('Provisional zone').reset_index(name='Records'),
                 hide_index=True, width='stretch')


def go_to(page):
    """Switch the sidebar page after a workspace action is chosen."""
    st.session_state.page = page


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
    """Review one uploaded row or a manually entered account."""
    st.title('Review one account')
    st.caption('Use an exported account row when available. Nothing is saved by this app.')
    st.warning('Educational demo: use anonymized sample data only, not real customer records.')
    method = st.radio('Account details', ['Upload a CSV row', 'Enter details manually'], horizontal=True)
    if method == 'Upload a CSV row':
        download_template()
        upload = st.file_uploader('Choose a CSV containing one account', type='csv')
        if upload is None:
            return
        data = read_upload(upload)
        if data is None:
            return
        if len(data) != 1:
            st.error('This page accepts exactly one account. Use Review a file for multiple rows.')
            return
        show_customer_result(data.iloc[0].to_dict(), low_threshold)
        return
    show_manual_entry(low_threshold)


def show_manual_entry(low_threshold):
    """Collect a manual account record and show its result."""
    with st.form('customer'):
        customer = customer_inputs()
        submitted = st.form_submit_button('Check default risk')
    if not submitted:
        return
    if any(value is None for value in customer.values()):
        st.warning('Enter the credit limit and all six months of bills, payments, and repayment codes.')
        return
    show_customer_result(customer, low_threshold)


def download_template():
    """Offer a blank CSV with the required column names only."""
    template = pd.DataFrame(columns=['ID'] + MODEL_COLUMNS)
    st.download_button('Download blank CSV template', template.to_csv(index=False),
                       'credit_review_template.csv', 'text/csv')


def read_upload(upload):
    """Check an uploaded file before it reaches the scoring pipeline."""
    try:
        data = clean_data(pd.read_csv(upload), require_target=False)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        st.error(f'CSV could not be scored: {error}')
        return None
    if data.empty:
        st.error('The uploaded CSV has no account rows.')
        return None
    return data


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
    st.subheader('Account details to review')
    st.caption('These are approximate associations from a separate explanation analysis.')
    reasons = explain_customer(saved['explainer'], customer)
    for reason in reasons:
        st.write('•', reason)
    if not reasons:
        st.write('No specific account detail stood out in the explanation analysis.')
    st.caption('These observations do not establish the cause of a missed payment.')


def show_batch(low_threshold):
    """Validate, score, and download an uploaded CSV without saving it."""
    st.title('Review a customer file')
    st.warning('Educational demo: upload anonymized sample data only, not real customer records.')
    download_template()
    upload = st.file_uploader('Upload a CSV with the required six-month columns', type='csv')
    st.caption('The blank template has every required heading. ID helps identify rows but is not used in scoring.')
    if upload is None:
        return
    data = read_upload(upload)
    if data is None:
        return
    display_batch_results(data, low_threshold)


def display_batch_results(data, low_threshold):
    """Show scored rows, expected loss, workload, and CSV download."""
    data.insert(0, 'CSV row', range(2, len(data) + 2))
    data['default_probability'] = score(data)
    data['review_zone'] = zone(data['default_probability'], low_threshold, threshold)
    data['expected_loss'] = expected_loss(data['default_probability'], data['LIMIT_BAL'])
    a, b = st.columns(2)
    a.metric('Accounts in file', f'{len(data):,}')
    b.metric('Estimated total loss (TWD)', f"{data['expected_loss'].sum():,.0f}")
    st.subheader('Review queue')
    group = st.selectbox('Show accounts', ['All', 'Manual Review', 'Reject', 'Approve'])
    visible = data if group == 'All' else data[data['review_zone'] == group]
    st.caption(f'{len(visible):,} accounts shown, ordered by estimated loss. The full scored file is available below.')
    columns = ['CSV row'] + (['ID'] if 'ID' in data else [])
    columns += ['default_probability', 'review_zone', 'expected_loss']
    st.dataframe(visible.sort_values('expected_loss', ascending=False)[columns],
                 hide_index=True, width='stretch')
    st.download_button('Download scored CSV', data.to_csv(index=False), 'scored_customers.csv', 'text/csv')


def show_simulator():
    """Recalculate validation errors and costs under changed assumptions."""
    st.title('Review policy')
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


page = st.sidebar.radio('Page', ['Overview', 'Review one account', 'Review a file', 'Review policy'], key='page')
low = st.sidebar.slider('Low threshold for provisional approval', 0.0, float(threshold),
                        float(round(threshold / 2, 2)), 0.01)
if page == 'Overview':
    show_overview(low)
elif page == 'Review one account':
    show_single(low)
elif page == 'Review a file':
    show_batch(low)
else:
    show_simulator()
st.divider()
st.caption('Decision-support tool. Costs are assumptions. Final lending decisions require human approval.')
