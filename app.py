"""Four-page decision-support demonstration for a bank credit officer."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.cost import (best_threshold, counts, expected_loss, low_cutoff_for_capacity,
                      score_batch, sensitivity_table, threshold_table, zone)
from src.data_prep import MODEL_COLUMNS, read_customer_csv
from src.reasons import explain_customer
from src.settings import MODEL_FILE

st.set_page_config(page_title='Credit Risk Review', layout='wide')
style = (Path(__file__).parent / '.streamlit' / 'style.css').read_text(encoding='utf-8')
st.markdown(f'<style>{style}</style>', unsafe_allow_html=True)
if not MODEL_FILE.is_file():
    st.error('Trained model is missing. Run: python -m src.train')
    st.stop()
saved = joblib.load(MODEL_FILE)
model, threshold = saved['model'], saved['threshold']
labels, probabilities = saved['validation_labels'], saved['validation_probabilities']
cost_fp, cost_fn = saved['cost_fp'], saved['cost_fn']


def score(frame):
    """Use the same saved pipeline for one record or a batch."""
    return model.predict_proba(frame[MODEL_COLUMNS])[:, 1]


def priority_style(value):
    """Colour only the review-priority label in an uploaded queue."""
    colours = {'Routine review': ('#E7F4EB', '#1D5F45'),
               'Manual review': ('#FFF2CC', '#805700'),
               'Priority review': ('#FCE8E6', '#9A2E28')}
    background, foreground = colours[value]
    return f'background-color: {background}; color: {foreground}; font-weight: 700'


def show_priority_legend(low_threshold):
    """Explain the current queue cutoffs beside coloured results."""
    st.caption(f'Green · Routine: below {low_threshold:.0%}  |  '
               f'Amber · Manual: {low_threshold:.0%} to below {threshold:.0%}  |  '
               f'Red · Priority: {threshold:.0%} or above. '
               'These are review priorities, not lending decisions.')


def show_overview():
    """Offer the officer a clear path into the three review tasks."""
    st.caption('CREDIT OPERATIONS  /  EDUCATIONAL DEMONSTRATION')
    st.title('Account risk review')
    st.write('Start with an anonymized account export. The review priority helps direct attention; it does not decide credit eligibility.')
    st.subheader('Choose your task')
    batch, single = st.columns(2)
    with batch:
        with st.container(border=True):
            st.markdown('#### Review a file')
            st.write('Upload several accounts, filter the priority queue, and download the scored file.')
            st.button('Review a file', type='primary', on_click=go_to, args=('Review a file',))
    with single:
        with st.container(border=True):
            st.markdown('#### Review one account')
            st.write('Upload one account row or enter its six-month history manually.')
            st.button('Review one account', on_click=go_to, args=('Review one account',))
    st.caption('No bank database is connected. Uploaded rows are processed in memory and are not retained by this app.')


def go_to(page):
    """Switch the sidebar page after a workspace action is chosen."""
    st.session_state.page = page


def customer_inputs():
    """Collect only the 19 fields used by the final model."""
    values = {'LIMIT_BAL': st.number_input('Credit limit (Taiwan dollars) — required',
                                          min_value=1.0, value=None)}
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
        sample_file = Path(__file__).parent / 'examples' / 'bank_officer_single.csv'
        sample_column, template_column = st.columns(2)
        with sample_column:
            st.download_button('Download one-account example', sample_file.read_bytes(),
                               sample_file.name, 'text/csv')
        with template_column:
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
        submitted = st.form_submit_button('Calculate review estimate')
    if not submitted:
        return
    if customer['LIMIT_BAL'] is None:
        st.error('Credit limit is blank. Enter it in the first field above, then calculate again.')
        return
    if any(value is None for value in customer.values()):
        st.warning('Complete every month’s repayment code, bill, and paid amount, then calculate again.')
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
        data = read_customer_csv(upload)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        st.error(f'CSV could not be scored: {error}')
        return None
    return data


def show_customer_result(customer, low_threshold):
    """Display one prediction with human-review and explanation caveats."""
    probability = float(score(pd.DataFrame([customer]))[0])
    priority = zone([probability], low_threshold, threshold)[0]
    st.subheader('Review summary')
    with st.container(border=True):
        a, b, c = st.columns(3)
        a.caption('Review priority')
        badge = priority.lower().replace(' ', '-')
        a.markdown(f'<span class="priority-badge {badge}">{priority}</span>',
                   unsafe_allow_html=True)
        b.metric('Next-month default estimate', f'{probability:.1%}')
        c.metric('Estimated exposure loss', f'{expected_loss(probability, customer["LIMIT_BAL"]):,.0f} TWD')
    st.caption('This is a risk estimate from historical data. An officer makes the lending decision.')
    show_priority_legend(low_threshold)
    show_latest_payment_what_if(customer, probability)
    show_history(customer)
    st.subheader('Points to check')
    st.caption('Approximate associations from a separate explanation analysis; they are not causes.')
    reasons = explain_customer(saved['explainer'], customer)
    for reason in reasons:
        st.write('•', reason)
    if not reasons:
        st.write('No specific account detail stood out in the explanation analysis.')
    with st.expander('Assumed cost calculation'):
        st.write(f'If a default is missed: {probability * cost_fn:,.0f} cost units. '
                 f'If a non-default is flagged: {(1 - probability) * cost_fp:,.0f} cost units.')
        st.caption('Expected loss is in Taiwan dollars; cost-matrix values are assumed cost units on a different scale.')
        st.caption('Illustrative costs only; they are not bank charges or a decision rule for this individual.')


def show_latest_payment_what_if(customer, probability):
    """Show an illustrative score if the latest repayment were current."""
    if customer['PAY_1'] <= 0:
        return
    changed = customer.copy()
    changed['PAY_1'] = 0
    revised = float(score(pd.DataFrame([changed]))[0])
    st.write(f'If the latest repayment were current: **{probability:.1%} → {revised:.1%}**')
    st.caption('An estimate from historical patterns, not a promise or a cause.')


def show_history(customer, expanded=False):
    """Let the officer verify the six recorded months behind a score."""
    rows = []
    for month in range(1, 7):
        rows.append({'Month': f'{month} (most recent)' if month == 1 else str(month),
                     'Repayment code': int(customer[f'PAY_{month}']),
                     'Bill (TWD)': float(customer[f'BILL_AMT{month}']),
                     'Paid (TWD)': float(customer[f'PAY_AMT{month}'])})
    with st.expander('Verify six-month account history', expanded=expanded):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')


def show_batch(low_threshold):
    """Validate, score, and download an uploaded CSV without saving it."""
    st.title('Review a customer file')
    st.warning('Educational demo: upload anonymized sample data only, not real customer records.')
    choices = {'10 accounts': 'bank_officer_small.csv',
               '30 accounts': 'bank_officer_upload.csv',
               '500 accounts': 'bank_officer_large.csv'}
    size = st.selectbox('Choose a practice file', list(choices), index=1)
    sample_file = Path(__file__).parent / 'examples' / choices[size]
    sample_column, template_column = st.columns(2)
    with sample_column:
        st.download_button('Download filled sample CSV', sample_file.read_bytes(),
                           sample_file.name, 'text/csv')
    with template_column:
        download_template()
    st.caption(f'The selected file contains {size} from historical UCI records. Download it, then upload it below.')
    upload = st.file_uploader('Upload a CSV with the required six-month columns', type='csv')
    st.caption('The blank template has every required heading. ID helps identify rows but is not used in scoring.')
    if upload is None:
        return
    data = read_upload(upload)
    if data is None:
        return
    display_batch_results(data, low_threshold, upload.file_id)


def display_batch_results(data, low_threshold, file_id):
    """Show scored rows, expected loss, workload, and CSV download."""
    data = score_batch(model, data, low_threshold, threshold)
    capacity = st.number_input('Manual reviews your team can handle per file',
                               min_value=0, value=None)
    if capacity is not None:
        low_threshold = low_cutoff_for_capacity(data['default_probability'], threshold, capacity)
        data['review_priority'] = zone(data['default_probability'], low_threshold, threshold)
        st.caption('This keeps manual reviews within the team’s capacity. It is a workload limit, not a cost-optimal rule.')
    workload = data['review_priority'].value_counts()
    st.write('Workload: ' + ' · '.join(
        f'{name}: {workload.get(name, 0)}' for name in ('Routine review', 'Manual review', 'Priority review')))
    a, b, c = st.columns(3)
    a.metric('Accounts in file', f'{len(data):,}')
    b.metric('Priority reviews', f"{(data['review_priority'] == 'Priority review').sum():,}")
    c.metric('Estimated total loss', f"{data['expected_loss'].sum():,.0f} TWD")
    st.subheader('Review queue')
    group = st.selectbox('Review priority', ['All', 'Priority review', 'Manual review', 'Routine review'])
    visible = data if group == 'All' else data[data['review_priority'] == group]
    search = st.text_input('Find CSV row or account ID', placeholder='Optional')
    if search:
        row_match = visible['CSV row'].astype(str).str.contains(search, regex=False)
        id_match = visible['ID'].astype(str).str.contains(search, regex=False) if 'ID' in visible else False
        visible = visible[row_match | id_match]
    visible = visible.copy()
    visible['Default estimate (%)'] = visible['default_probability'] * 100
    st.caption(f'{len(visible):,} accounts shown, ordered by estimated loss. Select a row to see its six-month history.')
    columns = ['CSV row'] + (['ID'] if 'ID' in data else [])
    columns += ['review_priority', 'Default estimate (%)', 'expected_loss']
    ordered = visible.sort_values('expected_loss', ascending=False)
    selected = st.dataframe(ordered[columns].style.map(priority_style, subset=['review_priority']),
                 hide_index=True, width='stretch', key=f'batch_queue_{file_id}_{group}_{search}',
                 on_select='rerun', selection_mode='single-row',
                 column_config={
                     'review_priority': st.column_config.TextColumn('Review priority'),
                     'Default estimate (%)': st.column_config.NumberColumn(format='%.1f'),
                     'expected_loss': st.column_config.NumberColumn('Estimated loss (TWD)', format='%.0f')})
    if selected.selection.rows:
        customer = ordered.iloc[selected.selection.rows[0]]
        st.subheader(f'Six-month history · CSV row {int(customer["CSV row"])}')
        show_history(customer.to_dict(), expanded=True)
    show_priority_legend(low_threshold)
    st.download_button('Download scored CSV', data.to_csv(index=False), 'scored_customers.csv', 'text/csv')


def show_simulator():
    """Recalculate validation errors and costs under changed assumptions."""
    st.title('Review policy')
    st.caption('Explore how assumed error costs change the review cutoff on historical evaluation records.')
    false_positive_cost = st.slider('Cost of a false alarm', 1000, 100000, cost_fp, 1000)
    false_negative_cost = st.slider('Cost of a missed default', 1000, 200000, cost_fn, 1000)
    table = threshold_table(labels, probabilities, false_positive_cost, false_negative_cost)
    optimal = best_threshold(table)
    chosen = st.slider('Review threshold', 0.01, 0.99, float(threshold), 0.01)
    measured = counts(labels, probabilities, chosen)
    cost = measured['false_positive'] * false_positive_cost + measured['false_negative'] * false_negative_cost
    a, b, c = st.columns(3)
    a.metric('Assumed total cost', f'{cost:,.0f}')
    b.metric('Missed defaults', measured['false_negative'])
    c.metric('False alarms', measured['false_positive'])
    defaults = measured['true_positive'] + measured['false_negative']
    non_defaults = measured['true_negative'] + measured['false_positive']
    st.write(f'Defaults flagged: **{measured["true_positive"] / defaults:.1%}** · '
             f'Non-defaults flagged: **{measured["false_positive"] / non_defaults:.1%}** · '
             f'Records below cutoff: **{(probabilities < chosen).mean():.1%}**')
    st.write(f'Lowest-cost cutoff under these assumptions: **{optimal:.0%}**')
    theoretical = false_positive_cost / (false_positive_cost + false_negative_cost)
    show_cost_chart(table, optimal, chosen, theoretical)
    show_policy_details(false_positive_cost, false_negative_cost, theoretical)
    st.caption('A false alarm flags a non-default; a missed default leaves a default unflagged. Correct flags have zero assumed cost here.')


def show_policy_details(cost_fp, cost_fn, theoretical):
    """Show the assumed cost matrix and how its ratio shifts the cutoff."""
    with st.expander('Cost assumptions and sensitivity'):
        matrix = pd.DataFrame({'Not flagged': ['0', f'{cost_fn:,}'],
                               'Flagged': [f'{cost_fp:,}', '0']},
                              index=['No default', 'Default'])
        st.write('Assumed cost matrix (cost units):')
        st.table(matrix)
        st.write(f'Theoretical break-even cutoff: {cost_fp:,} / ({cost_fp:,} + {cost_fn:,}) = **{theoretical:.1%}**.')
        st.caption('This theoretical rule assumes well-calibrated probabilities; the chart uses measured validation cost.')
        st.caption('Expected loss is in Taiwan dollars; cost-matrix values are assumed cost units on a different scale.')
        sensitivity = sensitivity_table(labels, probabilities, cost_fp)
        st.write('Best measured cutoff when the missed-default cost changes relative to the false-alarm cost:')
        st.line_chart(sensitivity.set_index('FN_to_FP_ratio')['best_threshold'])


def show_cost_chart(table, optimal, chosen, theoretical):
    """Mark the measured, selected, and theoretical review cutoffs."""
    figure, axis = plt.subplots(figsize=(7, 3))
    axis.plot(table['threshold'], table['total_cost'], label='Assumed validation cost')
    axis.axvline(optimal, color='green', linestyle='--', label=f'Lowest cost: {optimal:.0%}')
    axis.axvline(chosen, color='orange', linestyle=':', label=f'Current: {chosen:.0%}')
    axis.axvline(theoretical, color='slateblue', linestyle='-.', label=f'Break-even: {theoretical:.0%}')
    axis.set(xlabel='Review threshold', ylabel='Assumed cost units')
    axis.legend(); figure.tight_layout()
    st.pyplot(figure); plt.close(figure)


st.sidebar.caption('CREDIT OPERATIONS')
st.sidebar.title('Review workspace')
page = st.sidebar.radio('Workspace', ['Overview', 'Review one account', 'Review a file', 'Review policy'], key='page')
with st.sidebar.expander('Review settings'):
    low = st.slider('Routine review cutoff', 0.0, float(threshold),
                    float(round(threshold / 2, 2)), 0.01)
    st.caption('This changes the routine/manual split only. It does not change the saved model or lending decisions.')
st.sidebar.caption('Educational demonstration · CSV uploads only')
if page == 'Overview':
    show_overview()
elif page == 'Review one account':
    show_single(low)
elif page == 'Review a file':
    show_batch(low)
else:
    show_simulator()
st.divider()
st.caption(f'Historical-data decision support · Saved assumptions: false alarm {cost_fp:,}, '
           f'missed default {cost_fn:,} cost units · Every lending decision requires human review.')
