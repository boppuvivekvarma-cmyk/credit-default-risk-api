const form=document.querySelector('#assessmentForm');

const steps=[...document.querySelectorAll('.form-step')];

const errorBox=document.querySelector('#formError');

const payKeys=['PAY_6','PAY_5','PAY_4','PAY_3','PAY_2','PAY_0'];

let current=0;

const repayment=document.querySelector('#repaymentFields');

const amounts=document.querySelector('#amountFields');

for(let m=1;m<=6;m++){

  const payKey=payKeys[m-1];

  const options=[['-2','No bill or payment due'],['-1','Paid in full'],['0','On time / no delay'],...Array.from({length:8},(_,i)=>[String(i+1),`${i+1} month${i?'s':''} late`])];

  const card=document.createElement('div');card.className='month-card';

  card.innerHTML=`<h4>Month ${m}${m===6?' · most recent':''}</h4><label class="field"><span>Repayment status</span><select name="${payKey}" required><option value="">Choose status</option>${options.map(([v,t])=>`<option value="${v}">${t}</option>`).join('')}</select></label>`;

  repayment.append(card);

  const original=7-m;

  const bill=document.createElement('div');bill.className='month-card';

  bill.innerHTML=`<h4>Month ${m}${m===6?' · most recent':''}</h4><label class="field"><span>Bill amount</span><input name="BILL_AMT${original}" type="number" inputmode="decimal" step="any" required placeholder="e.g. 3000"></label><label class="field"><span>Amount paid</span><input name="PAY_AMT${original}" type="number" inputmode="decimal" min="0" step="any" required placeholder="e.g. 1000"></label>`;

  amounts.append(bill);

}

function showStep(n){current=n;steps.forEach((s,i)=>s.classList.toggle('hidden',i!==n));document.querySelectorAll('[data-step-indicator]').forEach((s,i)=>{s.classList.toggle('active',i===n);s.classList.toggle('done',i<n)});document.querySelector('#progressText').textContent=`Step ${n+1} of 2`;document.querySelector('#backButton').classList.toggle('hidden',n===0);document.querySelector('#nextButton').classList.toggle('hidden',n===1);document.querySelector('#submitButton').classList.toggle('hidden',n!==1);errorBox.classList.add('hidden')}

function validateStep(n){const fields=[...steps[n].querySelectorAll('input,select')];for(const field of fields){field.setAttribute('aria-invalid',String(!field.checkValidity()));if(!field.checkValidity()){errorBox.textContent='Please complete the highlighted field with a valid value.';errorBox.classList.remove('hidden');field.focus();field.reportValidity();return false}}errorBox.classList.add('hidden');return true}

document.querySelector('#nextButton').addEventListener('click',()=>{if(validateStep(current))showStep(current+1)});

document.querySelector('#backButton').addEventListener('click',()=>showStep(current-1));

form.addEventListener('input',e=>{if(e.target.matches('input,select'))e.target.removeAttribute('aria-invalid')});

function numberFormat(n){return new Intl.NumberFormat(undefined,{maximumFractionDigits:0}).format(n)}

function drawChart(features){const bills=Array.from({length:6},(_,i)=>features[`BILL_AMT${6-i}`]);const pays=Array.from({length:6},(_,i)=>features[`PAY_AMT${6-i}`]);const max=Math.max(1,...bills.map(v=>Math.max(0,v)),...pays);const chart=document.querySelector('#historyChart');chart.replaceChildren();for(let i=0;i<6;i++){const month=document.createElement('div');month.className='chart-month';const bars=document.createElement('div');bars.className='bars';for(const [value,type] of [[Math.max(0,bills[i]),'bill'],[pays[i],'pay']]){const bar=document.createElement('div');bar.className=`bar ${type}`;bar.style.height=`${Math.max(1,value/max*100)}%`;bar.title=`Month ${i+1} ${type}: ${numberFormat(value)}`;bars.append(bar)}const label=document.createElement('div');label.className='month-label';label.textContent=`Month ${i+1}`;const values=document.createElement('div');values.className='month-values';values.textContent=`${numberFormat(bills[i])} / ${numberFormat(pays[i])}`;month.append(bars,label,values);chart.append(month)}chart.setAttribute('aria-label',`Six-month chart. Bills: ${bills.join(', ')}. Payments: ${pays.join(', ')}.`);const late=payKeys.filter(k=>features[k]>0).length;document.querySelector('#lateSummary').textContent=late===0?'No late-payment months were entered.':`${late} of the 6 months were marked as late payments.`}

form.addEventListener('submit',async e=>{e.preventDefault();if(!validateStep(1))return;const features=Object.fromEntries([...new FormData(form)].map(([k,v])=>[k,Number(v)]));const button=document.querySelector('#submitButton');button.disabled=true;button.textContent='Calculating…';try{const response=await fetch('/assessment',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});if(!response.ok)throw new Error(response.status===422?'Some values were rejected. Please check your entries.':'The model is unavailable right now. Please try again shortly.');const result=await response.json();document.querySelector('#probability').textContent=`${(result.default_probability*100).toFixed(1)}%`;document.querySelector('#decisionText').textContent=result.predicted_class?'Flagged for review under the project’s cost policy.':'Not flagged for review under the project’s cost policy.';document.querySelector('#riskTitle').textContent=result.predicted_class?'Review suggested':'No review flag';document.querySelector('#riskDescription').textContent=result.predicted_class?'The model’s estimated probability is above its selected review threshold. This is not a finding that you will default.':'The model’s estimated probability is below its selected review threshold. This is not a guarantee that you will not default.';document.querySelector('#thresholdText').textContent=`Review threshold: ${(result.decision_threshold*100).toFixed(1)}%. This threshold reflects hypothetical costs assigned to missed defaults and false alarms.`;drawChart(features);document.querySelector('#results').classList.remove('hidden');document.querySelector('#results').scrollIntoView({behavior:'smooth',block:'start'})}catch(err){errorBox.textContent=err.message;errorBox.classList.remove('hidden')}finally{button.disabled=false;button.textContent='See my estimate'}});

document.querySelector('#newAssessment').addEventListener('click',()=>{form.reset();document.querySelector('#results').classList.add('hidden');showStep(0);document.querySelector('#assessment').scrollIntoView({behavior:'smooth'})});



const sample={LIMIT_BAL:50000,PAY_0:0,PAY_2:1,PAY_3:0,PAY_4:0,PAY_5:-1,PAY_6:0,BILL_AMT1:21000,BILL_AMT2:19000,BILL_AMT3:18000,BILL_AMT4:15000,BILL_AMT5:14000,BILL_AMT6:12000,PAY_AMT1:2500,PAY_AMT2:2200,PAY_AMT3:2000,PAY_AMT4:1800,PAY_AMT5:1800,PAY_AMT6:1500};

document.querySelector('#fillSample').addEventListener('click',()=>{for(const [key,value] of Object.entries(sample))form.elements[key].value=String(value);showStep(0);document.querySelector('#assessment').scrollIntoView({behavior:'smooth'});document.querySelector('#formError').classList.add('hidden')});

async function loadModelInfo(){
  const target=document.querySelector('#modelComparison');
  try{
    const response=await fetch('/model-info');
    if(!response.ok)throw new Error('Model details are unavailable.');
    const data=await response.json();
    target.replaceChildren();
    for(const row of data.model_comparison){
      const item=document.createElement('div');item.className='comparison-row';
      const name=document.createElement('strong');name.textContent=row.name;
      const values=document.createElement('span');values.textContent=`PR-AUC ${(row.metrics.pr_auc*100).toFixed(1)}% · Cost ${numberFormat(row.metrics.business_cost)}`;
      item.append(name,values);target.append(item);
    }
    const testCost=data.test_metrics, testStandard=data.test_at_050;
    document.querySelector('#testAccuracy').textContent=`Selected model: ${data.model_name}. On ${numberFormat(data.split_sizes.test)} untouched test cases, the 0.50 rule had ${(testStandard.accuracy*100).toFixed(1)}% accuracy and ${(testStandard.recall*100).toFixed(1)}% default recall. The cost rule had ${(testCost.accuracy*100).toFixed(1)}% accuracy and ${(testCost.recall*100).toFixed(1)}% recall, with more false alarms.`;
    const calibration=data.calibration_audit;
    document.querySelector('#calibrationSummary').textContent=`On test data, the probability Brier score was ${calibration.brier_score.toFixed(3)} (lower is better), compared with ${calibration.training_rate_baseline_brier.toFixed(3)} from predicting the same training default rate for everyone. The average calibration gap across ten probability bands was ${(calibration.expected_calibration_error*100).toFixed(1)} percentage points.`;
    const education=data.group_audit.education;
    const min=Math.min(...education.map(g=>g.false_positive_rate));
    const max=Math.max(...education.map(g=>g.false_positive_rate));
    const sex=data.group_audit.sex, age=data.group_audit.age;
    const gap=groups=>Math.abs(groups[0].recall-groups[1].recall)*100;
    document.querySelector('#groupSummary').textContent=`Under the selected rule, false-alarm rates across historical education groups ranged from ${(min*100).toFixed(1)}% to ${(max*100).toFixed(1)}%. Default-recall gaps were ${gap(sex).toFixed(1)} percentage points across the dataset's sex codes and ${gap(age).toFixed(1)} points across age groups. These are descriptive checks, not proof of fairness.`;
  }catch(err){target.textContent=err.message;document.querySelector('#calibrationSummary').textContent='Probability check unavailable.';document.querySelector('#groupSummary').textContent=''}
}
loadModelInfo();

const costForm=document.querySelector('#costForm');
costForm.addEventListener('submit',async e=>{
  e.preventDefault();const output=document.querySelector('#costOutput');const button=costForm.querySelector('button');
  const costs=Object.fromEntries([...new FormData(costForm)].map(([k,v])=>[k,Number(v)]));
  if(Object.values(costs).some(v=>!Number.isFinite(v)||v<=0)){output.textContent='Enter two positive cost values.';return}
  button.disabled=true;output.textContent='Calculating from validation results…';
  try{
    const response=await fetch('/optimize-threshold',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(costs)});
    if(!response.ok)throw new Error('Could not calculate the threshold. Please try again.');
    const result=await response.json(), optimized=result.optimized_validation, standard=result.standard_050_validation;
    output.replaceChildren();
    const heading=document.createElement('strong');heading.textContent=`Estimated best threshold: ${(result.optimal_threshold*100).toFixed(1)}%`;
    const intro=document.createElement('p');intro.textContent=`Assumed cost: ${numberFormat(costs.false_positive_cost)} per false alarm and ${numberFormat(costs.false_negative_cost)} per missed default. True positives and true negatives cost 0.`;
    const wrap=document.createElement('div');wrap.className='cost-table-wrap';
    const table=document.createElement('table');table.className='cost-table';
    const header=document.createElement('tr');for(const title of ['Rule','Precision','Default recall','False alarms','Missed defaults','Total cost']){const cell=document.createElement('th');cell.textContent=title;header.append(cell)}
    const thead=document.createElement('thead');thead.append(header);table.append(thead);
    const tbody=document.createElement('tbody');
    for(const [label,metric] of [['Standard 50%',standard],[`Lowest cost ${(result.optimal_threshold*100).toFixed(1)}%`,optimized]]){
      const row=document.createElement('tr');for(const value of [label,`${(metric.precision*100).toFixed(1)}%`,`${(metric.recall*100).toFixed(1)}%`,numberFormat(metric.false_positives),numberFormat(metric.false_negatives),numberFormat(metric.business_cost)]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}tbody.append(row)
    }
    table.append(tbody);wrap.append(table);
    const note=document.createElement('small');note.textContent=`Estimated reduction: ${numberFormat(result.estimated_cost_reduction)} cost units on validation data. These are hypothetical assumptions; changing them here does not recalculate the personal result above.`;
    output.append(heading,intro,wrap,note);
  }catch(err){output.textContent=err.message}finally{button.disabled=false}
});
