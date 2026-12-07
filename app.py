"""Decision-support demonstration for a bank credit officer."""
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.cost import (best_threshold, counts, expected_loss, low_cutoff_for_capacity,
                      score_batch, sensitivity_table, threshold_table, zone)
from src.data_prep import MODEL_COLUMNS, MONEY_COLUMNS, lookup_account, read_customer_csv
from src.dashboard import add_predictions, dashboard_counts, dashboard_frame
from src.reasons import explain_customer
from src.settings import INR_PER_TWD, MODEL_FILE
from src import storage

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
if storage.configured():
    try:
        storage.initialize()
    except Exception as error:
        st.error(f'MySQL is configured but unavailable: {error}. Check MYSQL_URL and the database server.')
        st.stop()


def inr(value):
    """Approximate INR display for source amounts recorded in TWD."""
    return f'₹{float(value) * INR_PER_TWD:,.0f}'


def currency_note():
    st.caption('Enter and upload money amounts in INR. Displayed rupee values use a fixed '
               '[7 Dec 2026 reference rate](https://www.xe.com/en-us/currencyconverter/convert/?Amount=1&From=TWD&To=INR); '
               'they are approximate, not live exchange values.')


def score(frame):
    """Use the same saved pipeline for one record or a batch."""
    return model.predict_proba(frame[MODEL_COLUMNS])[:, 1]


def sample_csv_in_inr(path, count=None):
    """Offer practice data in the same currency expected from uploads."""
    sample = read_customer_csv(path)
    if count is not None:
        sample = sample.head(count).copy()
    sample[MONEY_COLUMNS] = (sample[MONEY_COLUMNS] * INR_PER_TWD).round(2)
    return sample.to_csv(index=False)


@st.cache_resource
def get_shap_explainer():
    """Build the Random Forest explainer once per app process."""
    return shap.TreeExplainer(model.named_steps['classifier'])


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


def show_probability_meter(probability, priority):
    """Display the estimated probability with its review band."""
    band = {'Routine review': 'Low', 'Manual review': 'Medium',
            'Priority review': 'High'}[priority]
    colour = priority.lower().replace(' ', '-')
    st.markdown(f'<div class="probability-track"><div class="probability-fill {colour}" '
                f'style="width:{probability * 100:.1f}%"></div></div>',
                unsafe_allow_html=True)
    st.caption(f'{probability:.1%} estimated chance of default next month · {band} risk band based on review cutoffs')


def show_overview():
    """Show session prediction totals before the three review tasks."""
    overview_style = (Path(__file__).parent / '.streamlit' / 'overview.css').read_text(encoding='utf-8')
    st.markdown(f'<style>{overview_style}</style>', unsafe_allow_html=True)
    st.markdown('<div class="overview-eyebrow">CREDIT RISK INTELLIGENCE</div>', unsafe_allow_html=True)
    st.title('Portfolio overview')
    st.markdown('<div class="overview-intro">Monitor analyzed accounts, default estimates and review priorities.</div>', unsafe_allow_html=True)
    records = storage.load_accounts() if storage.configured() else st.session_state.get('dashboard_records', {})
    totals = dashboard_counts(records)
    cards = [('total', '◎', 'Total accounts analyzed', totals['total']),
             ('high', '△', 'High-risk accounts', totals['high']),
             ('medium', '◉', 'Medium-risk accounts', totals['medium']),
             ('low', '◇', 'Low-risk accounts', totals['low']),
             ('default', '↗', 'Predicted defaults', totals['defaults']),
             ('exposure', '▣', 'Portfolio exposure', 'N/A')]
    for start in (0, 3):
        for column, (tone, symbol, label, value) in zip(st.columns(3), cards[start:start + 3]):
            display_value = f'{value:,}' if isinstance(value, int) else value
            column.markdown(f'<div class="overview-kpi {tone}"><span class="kpi-symbol">{symbol}</span>'
                            f'<span class="kpi-number">{display_value}</span><span class="kpi-label">{label}</span></div>',
                            unsafe_allow_html=True)
    scope = ('Shared anonymized demo results from MySQL.' if storage.configured()
             else 'Results in this browser session only; MySQL is not configured.')
    st.markdown(f'<div class="overview-note">{scope} “Predicted defaults” counts accounts flagged at the saved {threshold:.0%} cutoff; risk bands use the review-priority cutoffs. '
                'Outstanding loan balances are unavailable, so exposure is N/A.</div>', unsafe_allow_html=True)
    show_dashboard_analytics(dashboard_frame(records))
    st.markdown('<div class="overview-section">What would you like to do?</div>', unsafe_allow_html=True)
    tasks = [('Review a file', 'Review a customer file', 'Upload a CSV of customer accounts, inspect priorities and download scored results.'),
             ('Review one account', 'Review one account', 'Find an account by ID, upload one row or enter six months manually.'),
             ('Review policy', 'Review policy', 'Explore how assumed false-alarm and missed-default costs affect the review cutoff.')]
    for destination, title, description in tasks:
        with st.container(border=True):
            st.markdown(f'<div class="overview-task-title">{title}</div><div class="overview-task-desc">{description}</div>',
                        unsafe_allow_html=True)
            st.button(f'Open {title}', key=f'overview_{destination}', on_click=go_to,
                      args=(destination,), width='stretch')
    st.caption('Educational demonstration · anonymized uploads only · MySQL stores analyzed inputs and results when configured.')


def show_dashboard_analytics(data):
    """Draw count distributions and the latest anonymized results."""
    st.markdown('<div class="overview-section">Portfolio analytics</div>', unsafe_allow_html=True)
    if data.empty:
        st.markdown('<div class="overview-panel">No accounts analyzed yet. Review one account or upload a file to populate these charts.</div>', unsafe_allow_html=True)
        return
    colours = {'High risk': '#C95E56', 'Medium risk': '#D5A144', 'Low risk': '#4B9B67'}
    left, right = st.columns(2)
    risk = data.risk_category.value_counts().reindex(colours, fill_value=0)
    with left:
        with st.container(border=True):
            st.markdown('<div class="overview-panel-title">Risk distribution</div><div class="overview-panel-subtitle">Accounts by review band</div>', unsafe_allow_html=True)
            fig, axis = plt.subplots(figsize=(5, 3), facecolor='#ffffff')
            active = risk[risk > 0]
            wedges, _ = axis.pie(active.values, colors=[colours[name] for name in active.index],
                                  wedgeprops={'width': .37, 'edgecolor': '#ffffff'}, startangle=90)
            axis.legend(wedges, [f'{name} · {count:,} ({count / len(data):.0%})'
                                 for name, count in active.items()], loc='lower center',
                        bbox_to_anchor=(.5, -.12), ncol=3, frameon=False,
                        labelcolor='#33483b', fontsize=8)
            axis.axis('equal')
            st.pyplot(fig, width='stretch')
            plt.close(fig)
    with right:
        with st.container(border=True):
            st.markdown('<div class="overview-panel-title">Predicted defaults</div><div class="overview-panel-subtitle">Flagged versus not flagged at the saved cutoff</div>', unsafe_allow_html=True)
            outcome = data.prediction.value_counts().reindex(['Default flagged', 'Not flagged'], fill_value=0)
            fig, axis = plt.subplots(figsize=(5, 3), facecolor='#ffffff')
            axis.set_facecolor('#ffffff')
            bars = axis.bar(outcome.index, outcome.values, color=['#C95E56', '#426DB0'], width=.55)
            axis.bar_label(bars, labels=[f'{count:,} ({count / len(data):.0%})' for count in outcome],
                           color='#33483b', padding=5)
            axis.set_ylim(0, max(outcome) * 1.3 + 1)
            axis.tick_params(colors='#4b5f52', labelsize=8)
            axis.yaxis.grid(True, color='#d8e1db', linestyle=':', alpha=.8)
            axis.set_axisbelow(True)
            for spine in axis.spines.values():
                spine.set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, width='stretch')
            plt.close(fig)
    st.markdown('<div class="overview-section">Exposure data</div>', unsafe_allow_html=True)
    exposure_columns = st.columns(3)
    for column, label in zip(exposure_columns, ('Total outstanding exposure',
                                                'High-risk exposure',
                                                'Predicted-default exposure')):
        column.metric(label, 'N/A')
    st.caption('N/A: uploaded records have credit limits and statement bills, but no verified outstanding loan balance. An exposure chart would misrepresent these data.')
    st.markdown('<div class="overview-section">Recently analyzed accounts</div>', unsafe_allow_html=True)
    recent = data.sort_values('analyzed_at', ascending=False).head(10).copy()
    recent['Default probability (%)'] = recent.default_probability * 100
    st.dataframe(recent[['account', 'Default probability (%)', 'risk_category',
                         'prediction', 'review_priority']], hide_index=True, width='stretch',
                 column_config={'account': 'Anonymized account ID',
                                'Default probability (%)': st.column_config.NumberColumn(format='%.1f')})


def record_dashboard(customers, probabilities, priorities, source):
    """Save validated inputs with successful scores when MySQL is configured."""
    previous = {} if storage.configured() else st.session_state.get('dashboard_records', {})
    updated = add_predictions(
        previous, customers, probabilities, priorities, threshold,
        datetime.now().astimezone().isoformat(timespec='microseconds'))
    if storage.configured():
        storage.upsert_accounts(updated, customers, source)
    else:
        st.session_state.dashboard_records = updated


def go_to(page):
    """Switch the sidebar page after a workspace action is chosen."""
    st.session_state.page = page


def customer_inputs():
    """Collect only the 19 fields used by the final model."""
    values = {'LIMIT_BAL': st.number_input('Credit limit (INR) — required',
                                          min_value=1.0, value=None)}
    st.caption('Enter rupee amounts here. The app converts them to the saved model’s training scale before prediction.')
    st.caption('Month 1 is most recent. Enter six months of statements from the same customer.')
    st.info('For each month, choose paid on time, a revolving balance with no recorded delay, or how many months late the payment was.')
    repayment_choices = {repayment_label(code): code for code in [-1] + list(range(0, 9))}
    for month in range(1, 7):
        st.markdown(f'**Month {month}{" · most recent" if month == 1 else ""}**')
        columns = st.columns(3)
        selected = columns[0].selectbox('Repayment status',
                                         ['Choose a status'] + list(repayment_choices),
                                         key=f'repayment_status_{month}')
        values[f'PAY_{month}'] = repayment_choices.get(selected)
        values[f'BILL_AMT{month}'] = columns[1].number_input('Bill (INR)', value=None,
                                                               key=f'bill_{month}')
        values[f'PAY_AMT{month}'] = columns[2].number_input('Paid (INR)', min_value=0.0,
                                                              value=None, key=f'paid_{month}')
    return values


def repayment_label(code):
    """Explain source repayment codes without changing the model values."""
    if code == -2:
        return 'No card spending recorded'
    if code == -1:
        return 'Paid on time'
    if code == 0:
        return 'Revolving balance / no recorded delay'
    return f'{code} month{"s" if code != 1 else ""} late'


def show_single(low_threshold):
    """Review one uploaded row or a manually entered account."""
    st.title('Review one account')
    st.caption('Use an exported account row when available. Save a result explicitly to add it to prediction history.')
    st.warning('Educational demo: use anonymized sample data only, not real customer records.')
    currency_note()
    show_customer_search(low_threshold)
    st.divider()
    st.subheader('Other ways to review one account')
    method = st.radio('Account details', ['Upload a CSV row', 'Enter details manually'], horizontal=True)
    if method == 'Upload a CSV row':
        sample_file = Path(__file__).parent / 'examples' / 'bank_officer_single.csv'
        sample_column, template_column = st.columns(2)
        with sample_column:
            st.download_button('Download one-account example', sample_csv_in_inr(sample_file),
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
        if st.session_state.get('single_recorded_file') != upload.file_id:
            probability = float(score(data)[0])
            priority = zone([probability], low_threshold, threshold)[0]
            record_dashboard(data, [probability], [priority], 'Single CSV')
            st.session_state.single_recorded_file = upload.file_id
        show_customer_result(data.iloc[0].to_dict(), low_threshold)
        return
    show_manual_entry(low_threshold)


def clear_customer_search():
    """Clear the current ID and its displayed match without removing the uploaded file."""
    st.session_state.customer_search_id = ''
    st.session_state.pop('search_matches', None)
    st.session_state.pop('search_analyzed_key', None)


def show_customer_search(low_threshold):
    """Find one exact ID in a session CSV, then score its saved feature row."""
    st.subheader('Search Customer Account')
    st.caption('Search only the anonymized CSV uploaded in this browser session. CSV money values must be in INR. ID is never used for prediction.')
    upload = st.file_uploader('Upload a customer dataset with an ID column', type='csv',
                              key='account_search_upload')
    if upload is not None and st.session_state.get('account_dataset_file') != upload.file_id:
        data = read_upload(upload)
        if data is not None:
            st.session_state.account_dataset = data
            st.session_state.account_dataset_file = upload.file_id
            st.session_state.account_dataset_name = upload.name
            st.session_state.pop('search_matches', None)
            st.session_state.pop('search_analyzed_key', None)
    data = st.session_state.get('account_dataset')
    if data is None:
        st.info('Upload a CSV here or on Review a file before searching by ID.')
    else:
        st.caption(f'Available file: {st.session_state.get("account_dataset_name", "uploaded CSV")} · {len(data):,} rows')
    st.text_input('Customer ID', key='customer_search_id', placeholder='Enter the exact ID, including leading zeros')
    search_col, clear_col = st.columns([1, 1])
    search = search_col.button('Search Account')
    clear_col.button('Clear Search', on_click=clear_customer_search)
    if search:
        st.session_state.pop('search_matches', None)
        st.session_state.pop('search_analyzed_key', None)
        if data is None:
            st.error('No customer dataset is available. Upload a CSV first.')
        else:
            try:
                matches = lookup_account(data, st.session_state.customer_search_id)
            except ValueError as error:
                st.error(str(error))
            else:
                if matches.empty:
                    st.warning('Customer ID not found in the uploaded CSV. Check the exact ID and try again.')
                else:
                    st.session_state.search_matches = matches
    matches = st.session_state.get('search_matches')
    if matches is None or matches.empty:
        return
    if len(matches) > 1:
        st.warning(f'{len(matches)} rows have this Customer ID. Select the correct CSV row before analyzing.')
        selected_index = st.selectbox('Matching CSV row', matches.index.tolist(),
                                      format_func=lambda index: f'CSV row {index + 2}')
    else:
        selected_index = matches.index[0]
    customer = matches.loc[selected_index].to_dict()
    st.write(f'Customer ID: **{customer["ID"]}** · CSV row {selected_index + 2}')
    a, b = st.columns(2)
    a.metric('Credit limit (approx. INR)', inr(customer['LIMIT_BAL']))
    b.metric('Latest statement bill (approx. INR)', inr(customer['BILL_AMT1']))
    st.caption(f'Latest bill-to-limit ratio: {max(customer["BILL_AMT1"], 0) / customer["LIMIT_BAL"]:.1%}. This is not a verified current outstanding balance.')
    show_history(customer)
    account_key = (str(customer['ID']), int(selected_index))
    if st.button('Analyze Credit Risk'):
        probability = float(score(pd.DataFrame([customer]))[0])
        priority = zone([probability], low_threshold, threshold)[0]
        record_dashboard(pd.DataFrame([customer]), [probability], [priority], 'CSV ID search')
        st.session_state.search_analyzed_key = account_key
    if st.session_state.get('search_analyzed_key') == account_key:
        show_customer_result(customer, low_threshold, include_history=False)


def show_manual_entry(low_threshold):
    """Collect a manual account record and show its result."""
    with st.form('customer'):
        customer = customer_inputs()
        submitted = st.form_submit_button('Calculate review estimate')
    if submitted and customer['LIMIT_BAL'] is None:
        st.error('Credit limit is blank. Enter it in the first field above, then calculate again.')
        return
    if submitted and any(value is None for value in customer.values()):
        st.warning('Complete every month’s repayment code, bill, and paid amount, then calculate again.')
        return
    if submitted:
        st.session_state.manual_customer = {
            name: value if name.startswith('PAY_') else value / INR_PER_TWD
            for name, value in customer.items()}
        customer = st.session_state.manual_customer
        probability = float(score(pd.DataFrame([customer]))[0])
        priority = zone([probability], low_threshold, threshold)[0]
        record_dashboard(pd.DataFrame([customer]), [probability], [priority], 'Manual entry')
    if 'manual_customer' in st.session_state:
        show_customer_result(st.session_state.manual_customer, low_threshold)


def download_template():
    """Offer a blank CSV with the required column names only."""
    template = pd.DataFrame(columns=['ID'] + MODEL_COLUMNS)
    st.download_button('Download blank CSV template', template.to_csv(index=False),
                       'credit_review_template.csv', 'text/csv')


def read_upload(upload):
    """Check an uploaded file before it reaches the scoring pipeline."""
    try:
        data = read_customer_csv(upload, amounts_in_inr=True)
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        st.error(f'CSV could not be scored: {error}')
        return None
    return data


def show_customer_result(customer, low_threshold, include_history=True):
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
        c.metric('Estimated exposure loss (approx. INR)', inr(expected_loss(probability, customer['LIMIT_BAL'])))
    st.caption('This is a risk estimate from historical data. An officer makes the lending decision.')
    st.write(f'Model classification at the saved {threshold:.0%} review cutoff: '
             f'**{"Default flagged" if probability >= threshold else "Not flagged"}**. '
             'This is not an approval or rejection.')
    show_probability_meter(probability, priority)
    show_priority_legend(low_threshold)
    if st.button('Save result to history', key='save_single_result'):
        save_history_rows(pd.DataFrame([{'account': str(customer.get('ID', 'Manual entry')),
                                         'default_probability': probability,
                                         'review_priority': priority}]), 'One account')
        st.success('Saved. Open Prediction history to compare it.')
    show_latest_payment_what_if(customer, probability)
    if include_history:
        show_history(customer)
    st.subheader('Points to check')
    st.caption('SHAP estimates how each feature moved this model’s result from its average prediction. These are not causes or lending reasons.')
    reasons = explain_customer(model, customer, get_shap_explainer())
    st.session_state.last_result = {'probability': probability, 'priority': priority,
                                    'reasons': reasons}
    for reason, impact in reasons:
        direction = 'raised' if impact > 0 else 'lowered'
        st.write(f'• {reason} — {direction} the estimate by {abs(impact) * 100:.1f} percentage points')
    with st.expander('Assumed cost calculation'):
        st.write(f'If a default is missed: {probability * cost_fn:,.0f} cost units. '
                 f'If a non-default is flagged: {(1 - probability) * cost_fp:,.0f} cost units.')
        st.caption('Expected loss is shown in approximate INR; cost-matrix values are hypothetical units on a different scale.')
        st.caption('Illustrative costs only; they are not bank charges or a decision rule for this individual.')


def show_latest_payment_what_if(customer, probability):
    """Show an illustrative score if the latest repayment were current."""
    if customer['PAY_1'] <= 0:
        return
    changed = customer.copy()
    changed['PAY_1'] = -1
    revised = float(score(pd.DataFrame([changed]))[0])
    st.write(f'If the latest repayment were paid on time: **{probability:.1%} → {revised:.1%}**')
    st.caption('An estimate from historical patterns, not a promise or a cause.')


def show_history(customer, expanded=False):
    """Let the officer verify the six recorded months behind a score."""
    rows = []
    for month in range(1, 7):
        rows.append({'Month': f'{month} (most recent)' if month == 1 else str(month),
                     'Repayment status': repayment_label(int(customer[f'PAY_{month}'])),
                     'Bill (approx. INR)': round(float(customer[f'BILL_AMT{month}']) * INR_PER_TWD, 2),
                     'Paid (approx. INR)': round(float(customer[f'PAY_AMT{month}']) * INR_PER_TWD, 2)})
    with st.expander('Verify six-month account history', expanded=expanded):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')


def show_portfolio_breakdown(data):
    """Compare uploaded accounts by their latest repayment status."""
    groups = data['PAY_1'].gt(0).map({True: 'Delay recorded',
                                       False: 'Current or no delay'})
    summary = data.groupby(groups).agg(
        accounts=('default_probability', 'size'),
        average_default_estimate=('default_probability', 'mean'),
        priority_reviews=('review_priority', lambda values: (values == 'Priority review').sum()))
    summary['average_default_estimate'] *= 100
    with st.expander('Portfolio breakdown by latest repayment'):
        st.dataframe(summary, column_config={
            'average_default_estimate': st.column_config.NumberColumn(format='%.1f%%')})
        st.caption('Groups come from the uploaded repayment codes; income and loan categories are unavailable.')


def show_batch(low_threshold):
    """Validate, score, and download an uploaded CSV."""
    st.title('Review a customer file')
    st.warning('Educational demo: upload anonymized sample data only, not real customer records.')
    currency_note()
    sample_file = Path(__file__).parent / 'examples' / 'bank_officer_large.csv'
    available = 500
    size = st.selectbox('Number of sample accounts',
                        ['10', '30', '50', '100', '250', '500', 'Custom'], index=1)
    count = (st.number_input('Enter a sample size', min_value=1, max_value=available,
                             value=30, step=1) if size == 'Custom' else int(size))
    sample_column, template_column = st.columns(2)
    with sample_column:
        st.download_button(f'Download sample CSV ({count} accounts)',
                           sample_csv_in_inr(sample_file, count),
                           f'credit_review_sample_{count}.csv', 'text/csv')
    with template_column:
        download_template()
    st.caption(f'This downloads {count} historical UCI sample rows from the 500 available here. '
               'They are teaching examples, not live customer records. Upload the file below to score it.')
    upload = st.file_uploader('Upload a CSV with the required six-month columns', type='csv')
    st.caption('The blank template has every required heading. Enter CSV money values in INR. ID helps identify rows but is not used in scoring.')
    if upload is None:
        return
    data = read_upload(upload)
    if data is None:
        return
    st.session_state.account_dataset = data
    st.session_state.account_dataset_file = upload.file_id
    st.session_state.account_dataset_name = upload.name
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
    record_dashboard(data, data['default_probability'], data['review_priority'], 'CSV upload')
    workload = data['review_priority'].value_counts()
    st.write('Workload: ' + ' · '.join(
        f'{name}: {workload.get(name, 0)}' for name in ('Routine review', 'Manual review', 'Priority review')))
    a, b, c, d = st.columns(4)
    a.metric('Accounts in file', f'{len(data):,}')
    b.metric('Priority reviews', f"{(data['review_priority'] == 'Priority review').sum():,}")
    c.metric('Average default estimate', f"{data['default_probability'].mean():.1%}")
    d.metric('Estimated total loss (approx. INR)', inr(data['expected_loss'].sum()))
    show_portfolio_breakdown(data)
    if st.button('Save these results to history', key=f'save_batch_{file_id}'):
        accounts = data['ID'].astype(str) if 'ID' in data else data['CSV row'].map(lambda n: f'CSV row {n}')
        history_rows = data[['default_probability', 'review_priority']].copy()
        history_rows.insert(0, 'account', accounts.to_numpy())
        save_history_rows(history_rows, 'CSV upload')
        st.success(f'Saved {len(data):,} results.')
    st.subheader('Review queue')
    group = st.selectbox('Review priority', ['All', 'Priority review', 'Manual review', 'Routine review'])
    visible = data if group == 'All' else data[data['review_priority'] == group]
    search = st.text_input('Find CSV row or account ID', placeholder='Optional')
    if search:
        row_match = visible['CSV row'].astype(str).eq(search.strip())
        id_match = visible['ID'].astype(str).eq(search.strip()) if 'ID' in visible else False
        visible = visible[row_match | id_match]
    visible = visible.copy()
    visible['Default estimate (%)'] = visible['default_probability'] * 100
    st.caption(f'{len(visible):,} accounts shown, ordered by estimated loss. Select a row to see its six-month history.')
    columns = ['CSV row'] + (['ID'] if 'ID' in data else [])
    columns += ['review_priority', 'Default estimate (%)', 'Estimated loss (approx. INR)']
    ordered = visible.sort_values('expected_loss', ascending=False)
    ordered['Estimated loss (approx. INR)'] = ordered['expected_loss'] * INR_PER_TWD
    selected = st.dataframe(ordered[columns].style.map(priority_style, subset=['review_priority']),
                 hide_index=True, width='stretch', key=f'batch_queue_{file_id}_{group}_{search}',
                 on_select='rerun', selection_mode='single-row',
                 column_config={
                     'review_priority': st.column_config.TextColumn('Review priority'),
                     'Default estimate (%)': st.column_config.NumberColumn(format='%.1f'),
                     'Estimated loss (approx. INR)': st.column_config.NumberColumn(format='₹%.0f')})
    if selected.selection.rows:
        customer = ordered.iloc[selected.selection.rows[0]]
        st.subheader(f'Six-month history · CSV row {int(customer["CSV row"])}')
        show_history(customer.to_dict(), expanded=True)
    show_priority_legend(low_threshold)
    export = data.drop(columns='expected_loss').copy()
    export[MONEY_COLUMNS] = (export[MONEY_COLUMNS] * INR_PER_TWD).round(2)
    export['estimated_loss_inr_approx'] = data['expected_loss'] * INR_PER_TWD
    st.download_button('Download scored CSV', export.to_csv(index=False), 'scored_customers.csv', 'text/csv')


def save_history_rows(rows, source):
    """Save score metadata only; never retain statement amounts."""
    saved_at = datetime.now().astimezone().isoformat(timespec='microseconds')
    snapshot = rows.copy()
    snapshot.insert(0, 'saved_at', saved_at)
    snapshot.insert(1, 'source', source)
    if storage.configured():
        storage.append_history(snapshot)
    else:
        previous = st.session_state.get('prediction_history', pd.DataFrame())
        st.session_state.prediction_history = pd.concat([previous, snapshot], ignore_index=True)


def show_prediction_history():
    """Search, compare, and inspect changes in this session's saved estimates."""
    st.title('Prediction history')
    st.caption('Shared anonymized demo results in MySQL.' if storage.configured()
               else 'Results saved in this browser session only. Closing the session clears them.')
    history = storage.load_history() if storage.configured() else st.session_state.get('prediction_history')
    if history is None or history.empty:
        st.info('Save a result from Review one account or Review a file to begin.')
        return
    query = st.text_input('Search account ID or source')
    visible = history
    if query:
        visible = history[history.account.str.contains(query, case=False, regex=False) |
                          history.source.str.contains(query, case=False, regex=False)]
    st.metric('Saved results', f'{len(visible):,}')
    shown = visible.copy()
    shown['Default estimate (%)'] = shown.default_probability * 100
    st.dataframe(shown[['saved_at', 'source', 'account', 'Default estimate (%)', 'review_priority']],
                 hide_index=True, width='stretch', column_config={
                     'Default estimate (%)': st.column_config.NumberColumn(format='%.1f')})
    ids = visible.account.drop_duplicates().tolist()
    chosen = st.multiselect('Compare accounts', ids, max_selections=5)
    if chosen:
        comparison = visible[visible.account.isin(chosen)].copy()
        comparison['saved_at'] = pd.to_datetime(comparison.saved_at)
        st.line_chart(comparison, x='saved_at', y='default_probability', color='account')
        st.caption('Changes show different saved estimates; they do not prove that an account improved or worsened.')
    st.download_button('Download prediction history', history.to_csv(index=False),
                       'prediction_history.csv', 'text/csv')
    if not storage.configured() and st.button('Clear session history'):
        del st.session_state['prediction_history']
        st.rerun()


ASSISTANT_EXAMPLES = [
    'Why might an account be high risk?',
    'What does the default percentage mean?',
    'Which account details affect the estimate?',
    'What is the difference between routine, manual, and priority review?',
    'How do repayment delays affect the estimate?',
    'Why should I check the six-month history?',
    'What if a bill or payment amount is wrong?',
    'Why is portfolio exposure shown as N/A?',
    'How can someone improve financial readiness?',
    'Is this an official credit score or lending decision?',
]


ASSISTANT_ANSWERS = {
    ASSISTANT_EXAMPLES[1]: 'It is the model’s estimated chance that an account will default in the next month, based on the supplied historical inputs. For example, 20% means an estimate of about 20 out of 100 similar cases, not a certain outcome for this customer. Review it alongside the source record.',
    ASSISTANT_EXAMPLES[2]: 'The saved model uses credit limit and six months of repayment status, bill amounts, and payments. It also calculates summaries from those fields. Customer ID, sex, age, marriage and education are not model inputs. Check the six-month history on Review one account for the actual values supplied.',
    ASSISTANT_EXAMPLES[3]: 'Routine is below the adjustable lower cutoff; manual is between that cutoff and the saved cost-based cutoff; priority is at or above the saved cutoff. These labels order officer review. None approves or rejects credit.',
    ASSISTANT_EXAMPLES[4]: 'Recorded repayment delays are model inputs and may raise an estimate. The effect for one account depends on its other inputs. Review one account shows model-specific points to check; they are associations in the model, not proof of cause.',
    ASSISTANT_EXAMPLES[5]: 'Check the six months of repayment codes, bills and payments against the uploaded source. An incorrect or missing value can change the estimate. Month 1 is the most recent. Payment dates are unavailable, so bill and paid amounts alone cannot prove lateness.',
    ASSISTANT_EXAMPLES[6]: 'Correct the source CSV or manual entry, then run the analysis again. The new score replaces that account’s latest dashboard summary. Explicitly saved history keeps earlier estimates for comparison; the model never changes bank records.',
    ASSISTANT_EXAMPLES[7]: 'The uploaded data has a credit limit and monthly statement bills, but no verified outstanding loan balance. Neither a credit limit nor a bill is a reliable portfolio-exposure figure, so the dashboard shows N/A.',
    ASSISTANT_EXAMPLES[8]: 'General steps are to pay bills on time, keep balances manageable relative to available credit, and check credit reports for errors. This app does not calculate an official credit score or guarantee that these steps change its estimate.',
    ASSISTANT_EXAMPLES[9]: 'No. This is a historical-data risk estimate and review-priority aid. It is not an official credit score, an approval, a rejection, or a substitute for an officer’s review.',
}


def assistant_answer(question):
    """Return reviewed, limited guidance without an external AI service."""
    if question in ASSISTANT_ANSWERS:
        return ASSISTANT_ANSWERS[question]
    words = question.lower()
    if any(term in words for term in ('why', 'risk', 'reason', 'prediction', 'shap')):
        result = st.session_state.get('last_result')
        if result:
            points = '; '.join(f'{label} ({"raised" if impact > 0 else "lowered"} estimate by {abs(impact):.1%})'
                               for label, impact in result['reasons'])
            return (f'The last reviewed account had a {result["probability"]:.1%} estimated next-month default probability and {result["priority"].lower()}. Three model factors to check: {points}. SHAP shows how inputs moved this model’s estimate from its average; it does not prove a cause or provide an official lending reason.')
        return ('Review one account first, then ask this question again. Its Points to check show which recorded inputs raised or lowered the model estimate. These are model attributions, not causes or automatic lending reasons.')
    if any(term in words for term in ('improv', 'readiness', 'payment', 'credit score', 'help')):
        return ('General steps: pay bills on time, keep balances manageable relative to available credit, and check credit reports for errors. This app estimates next-month default risk; it does not calculate an official credit score or guarantee that these steps change this estimate. Source: https://www.consumerfinance.gov/consumer-tools/credit-reports-and-scores/how-to-rebuild-your-credit/')
    if any(term in words for term in ('threshold', 'flag', 'priority', 'cost')):
        return ('The saved review cutoff balances false alarms against missed defaults using hypothetical costs. A flag only tells an officer which record to inspect; it is not an approval or rejection decision. Open Review policy to see the tradeoff.')
    return ('I can explain a risk estimate, review priority, or general financial readiness. Choose one of the example questions below. I cannot access customer records or make lending decisions.')


def show_assistant():
    """A guided chat over approved explanations, without sending account data away."""
    st.title('Financial guidance assistant')
    st.caption('Guided answers for this demo. The last reviewed account can be summarized in this browser session; no external AI service is connected.')
    if 'assistant_messages' not in st.session_state:
        st.session_state.assistant_messages = []
    for message in st.session_state.assistant_messages:
        st.chat_message(message['role']).write(message['content'])
    chosen = st.selectbox('Example question', [''] + ASSISTANT_EXAMPLES)
    asked = st.button('Ask this question', disabled=not chosen)
    question = st.chat_input('Ask about risk estimates or general financial readiness')
    if question is None and asked:
        question = chosen
    if question:
        st.session_state.assistant_messages.append({'role': 'user', 'content': question})
        answer = assistant_answer(question)
        st.session_state.assistant_messages.append({'role': 'assistant', 'content': answer})
        st.chat_message('user').write(question)
        st.chat_message('assistant').write(answer)


def show_simulator():
    """Recalculate validation errors and costs under changed assumptions."""
    st.title('Review policy')
    st.caption('Explore how assumed error costs change the review cutoff on historical evaluation records.')
    false_positive_cost = st.slider('Cost of a false alarm', 1000, 100000, cost_fp, 1000)
    st.caption('False-alarm cost range: 1,000 to 100,000 assumed cost units.')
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
        st.caption('Displayed expected loss is approximate INR; cost-matrix values are hypothetical units on a different scale.')
        sensitivity = sensitivity_table(labels, probabilities, cost_fp)
        st.write('Best measured cutoff when the missed-default cost changes relative to the false-alarm cost:')
        st.line_chart(sensitivity.set_index('FN_to_FP_ratio')['best_threshold'])


def show_cost_chart(table, optimal, chosen, theoretical):
    """Mark the measured, selected, and theoretical review cutoffs."""
    figure, axis = plt.subplots(figsize=(7, 3))
    axis.plot(table['threshold'], table['total_cost'] / 1_000_000,
              label='Assumed validation cost')
    axis.axvline(optimal, color='green', linestyle='--', label=f'Lowest cost: {optimal:.0%}')
    axis.axvline(chosen, color='orange', linestyle=':', label=f'Current: {chosen:.0%}')
    axis.axvline(theoretical, color='slateblue', linestyle='-.', label=f'Break-even: {theoretical:.0%}')
    axis.set(xlabel='Review threshold', ylabel='Assumed cost (million units)')
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure, width='stretch')
    plt.close(figure)


st.sidebar.caption('CREDIT OPERATIONS')
st.sidebar.title('Review workspace')
page = st.sidebar.radio('Workspace', ['Overview Dashboard', 'Review one account', 'Review a file',
                                      'Review policy', 'Review settings', 'Prediction history',
                                      'Financial assistant'], key='page')
with st.sidebar.expander('Review settings'):
    low = st.slider('Routine review cutoff', 0.0, float(threshold),
                    float(round(threshold / 2, 2)), 0.01)
    st.caption('This changes the routine/manual split only. It does not change the saved model or lending decisions.')
st.sidebar.caption('Educational demonstration · CSV uploads only')
if page == 'Overview Dashboard':
    show_overview()
elif page == 'Review one account':
    show_single(low)
elif page == 'Review a file':
    show_batch(low)
elif page == 'Prediction history':
    show_prediction_history()
elif page == 'Financial assistant':
    show_assistant()
elif page == 'Review settings':
    st.title('Review settings')
    st.write(f'Routine review cutoff: **{low:.0%}**. Adjust it in the sidebar.')
    show_priority_legend(low)
    st.caption('This setting applies to the current browser session and changes only the routine/manual split.')
else:
    show_simulator()
st.divider()
st.caption(f'Historical-data decision support · Saved assumptions: false alarm {cost_fp:,}, '
           f'missed default {cost_fn:,} cost units · Every lending decision requires human review.')
