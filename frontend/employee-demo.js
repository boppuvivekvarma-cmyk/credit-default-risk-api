(function(){
const INR_PER_TWD=2.81;
const inr=new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR',maximumFractionDigits:2});
const count=new Intl.NumberFormat('en-IN');
let offset=0;
let cases=[];
let selectedId=null;
let totalCases=30000;
let currentRecord=null;

async function jsonResponse(url){
  const response=await fetch(url);
  if(!response.ok)throw new Error(`Could not load the sample data (${response.status}).`);
  return response.json();
}
function setText(selector,value){document.querySelector(selector).textContent=value}

function renderQueue(){
  const list=document.querySelector('#caseList');list.replaceChildren();
  for(const item of cases){
    const button=document.createElement('button');button.type='button';
    button.className='case-item'+(selectedId===item.dataset_id?' active':'');
    button.setAttribute('aria-label',`Open sample ${item.dataset_id}`);
    if(selectedId===item.dataset_id)button.setAttribute('aria-current','true');
    const left=document.createElement('span');
    const name=document.createElement('span');name.className='case-name';name.textContent=`Sample ${item.dataset_id}`;
    const sub=document.createElement('span');sub.className='case-sub';sub.textContent=`${item.flagged_for_review?'Review flag':'No review flag'} · ${item.underpaid_months}/6 below bill`;
    left.append(name,document.createElement('br'),sub);
    const score=document.createElement('span');score.className='case-score '+(item.flagged_for_review?'flag':'clear');
    score.textContent=`${(item.estimated_default_probability*100).toFixed(1)}%`;
    button.append(left,score);button.addEventListener('click',()=>openCase(item.dataset_id));list.append(button);
  }
  setText('#queueRange',cases.length?`${count.format(offset+1)}–${count.format(offset+cases.length)} OF ${count.format(totalCases)}`:'NO SAMPLES');
  document.querySelector('#prevCases').disabled=offset===0;
  document.querySelector('#nextCases').disabled=offset+cases.length>=totalCases;
}
async function loadQueue(nextOffset=0,selectFirst=false){
  const error=document.querySelector('#queueError');error.textContent='';
  try{
    const sort=document.querySelector('#employeeSort')?.value||'id';
    const filter=document.querySelector('#employeeFilter')?.value||'all';
    const data=await jsonResponse(`/employee-demo/cases?offset=${nextOffset}&limit=12&sort=${encodeURIComponent(sort)}&filter=${encodeURIComponent(filter)}`);
    offset=nextOffset;cases=data.cases;totalCases=data.total;renderQueue();
    if(cases.length&&(selectFirst||!selectedId))await openCase(cases[0].dataset_id);
  }catch(cause){error.textContent=cause.message}
}

function addObservation(text){const item=document.createElement('li');item.textContent=text;document.querySelector('#observations').append(item)}
function renderHistory(features){
  const months=Array.from({length:6},(_,i)=>({number:i+1,bill:features[`BILL_AMT${6-i}`]*INR_PER_TWD,paid:features[`PAY_AMT${6-i}`]*INR_PER_TWD}));
  const scale=Math.max(1,...months.flatMap(month=>[Math.max(0,month.bill),month.paid]));
  const tbody=document.querySelector('#historyRows');tbody.replaceChildren();
  for(const month of months){
    const row=document.createElement('tr');
    for(const value of [`Month ${month.number}`,inr.format(month.bill),inr.format(month.paid)]){
      const cell=document.createElement('td');cell.textContent=value;row.append(cell);
    }
    const barCell=document.createElement('td');
    const bars=document.createElement('div');bars.className='mini-bars';
    for(const [kind,amount] of [['bill',month.bill],['paid',month.paid]]){
      const bar=document.createElement('span');bar.className=`bar-${kind}`;
      bar.style.width=`${Math.max(1,Math.max(0,amount)/scale*100)}%`;bars.append(bar);
    }
    barCell.append(bars);row.append(barCell);
    const action=document.createElement('td');const update=document.createElement('button');
    update.type='button';update.className='employee-row-update';update.textContent='Preview change';
    update.setAttribute('aria-label',`Preview change to Month ${month.number}`);
    update.addEventListener('click',()=>openEmployeeEdit(month.number));
    action.append(update);row.append(action);tbody.append(row);
  }
  const observations=document.querySelector('#observations');observations.replaceChildren();
  const first=months[0].bill,last=months[5].bill;
  const difference=last-first;
  addObservation(difference>0?`The most recent bill is ${inr.format(difference)} higher than the oldest bill shown.`:difference<0?`The most recent bill is ${inr.format(-difference)} lower than the oldest bill shown.`:'The oldest and most recent bills have the same amount.');
  const lower=months.filter(month=>month.bill>0&&month.paid<month.bill).length;
  addObservation(lower?`${lower} of 6 displayed payments are below that month's bill. This does not show whether the minimum payment was met.`:'No displayed payment is below a positive bill.');
  addObservation(`The most recent bill is ${last>0?Math.round(last/(features.LIMIT_BAL*INR_PER_TWD)*100):0}% of the recorded credit limit.`);
}

function renderCase(record,edited=false){
    currentRecord=record;selectedId=record.dataset_id;renderQueue();
    setText('#caseTitle',`${edited?'Edited preview of sample record':'Sample record'} ${record.dataset_id}`);
    setText('#caseSubtitle',edited?'Session-only amounts · Queue sorting still uses the original model score':'Historical dataset reference · Six-month model estimate');
    const probability=record.estimated_default_probability*100;
    const flagged=record.decision==='flag_for_review';
    const percent=document.querySelector('#riskPercent');percent.textContent=`${probability.toFixed(1)}%`;
    percent.className=flagged?'flag':'';
    const decision=document.querySelector('#reviewDecision');
    decision.textContent=flagged?'Flagged for review':'No review flag';decision.className=flagged?'flag':'clear';
    setText('#reviewExplanation',flagged?'The saved model estimate meets or exceeds the review threshold. A staff member would inspect the record before any decision.':'The saved model estimate is below the review threshold. This does not guarantee repayment.');
    setText('#reviewThreshold',`${(record.decision_threshold*100).toFixed(0)}%`);
    renderHistory(record.features);
    document.querySelector('#caseContent').classList.remove('hidden');
    document.querySelector('#employeeEditForm').classList.add('hidden');
    setText('#employeeEditNote',edited?'Preview recalculated. No record was saved; the source dataset and other visitors’ views are unchanged.':'');
}
async function openCase(id){
  const error=document.querySelector('#caseError');error.textContent='';
  try{
    const record=await jsonResponse(`/six-month/by-id/${id}`);
    renderCase(record);
  }catch(cause){error.textContent=cause.message}
}

function openEmployeeEdit(month){
  if(!currentRecord)return;
  const form=document.querySelector('#employeeEditForm'),key=7-month;
  form.dataset.month=String(month);
  setText('#employeeEditTitle',`Preview a change to Month ${month}`);
  form.elements.bill.value=(currentRecord.features[`BILL_AMT${key}`]*INR_PER_TWD).toFixed(2);
  form.elements.paid.value=(currentRecord.features[`PAY_AMT${key}`]*INR_PER_TWD).toFixed(2);
  setText('#employeeEditError','');form.classList.remove('hidden');
  form.scrollIntoView({behavior:'smooth',block:'center'});form.elements.bill.focus();
}

async function loadEvidence(){
  try{
    const info=await jsonResponse('/six-month/model-info');
    const metrics=info.validation_metrics;
    setText('#costSummary',`The saved ${Math.round(info.threshold*100)}% threshold was selected on validation data using the stated cost assumptions. The measured total was ${count.format(metrics.business_cost)} assumed cost units.`);
    setText('#falseNegatives',count.format(metrics.false_negatives));
    setText('#falsePositives',count.format(metrics.false_positives));
    setText('#defaultRecall',`${(metrics.recall*100).toFixed(1)}%`);
  }catch(cause){setText('#costSummary','Saved validation results are unavailable right now.')}
}

if(document.querySelector('#caseList')){
  document.querySelector('#caseSearch').addEventListener('submit',event=>{
    event.preventDefault();const id=Number(document.querySelector('#caseId').value);
    if(Number.isInteger(id)&&id>=1&&id<=30000)openCase(id);
  });
  document.querySelector('#prevCases').addEventListener('click',()=>loadQueue(Math.max(0,offset-12),true));
  document.querySelector('#nextCases').addEventListener('click',()=>loadQueue(offset+12,true));
  for(const selector of ['#employeeSort','#employeeFilter']){
    document.querySelector(selector)?.addEventListener('change',()=>loadQueue(0,true));
  }
  document.querySelector('#employeeEditCancel').addEventListener('click',()=>document.querySelector('#employeeEditForm').classList.add('hidden'));
  document.querySelector('#employeeEditForm').addEventListener('submit',async event=>{
    event.preventDefault();if(!currentRecord)return;
    const form=event.currentTarget,key=7-Number(form.dataset.month),button=form.querySelector('[type=submit]');
    const features={...currentRecord.features};
    features[`BILL_AMT${key}`]=Number(form.elements.bill.value)/INR_PER_TWD;
    features[`PAY_AMT${key}`]=Number(form.elements.paid.value)/INR_PER_TWD;
    button.disabled=true;setText('#employeeEditError','');
    try{
      const response=await fetch('/six-month/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});
      if(!response.ok)throw new Error('Check both amounts and try again.');
      const result=await response.json();
      renderCase({...currentRecord,...result,features},true);
    }catch(cause){setText('#employeeEditError',cause.message)}
    finally{button.disabled=false}
  });
  loadQueue();loadEvidence();
}
})();
