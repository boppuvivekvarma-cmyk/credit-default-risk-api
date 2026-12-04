const list=document.querySelector('#profileList');
const errorBox=document.querySelector('#profileError');
if(location.pathname==='/research'){
  document.title='ClearPath | Faculty evidence';
  document.querySelector('.hero').classList.add('hidden');
  document.querySelector('.notice').classList.add('hidden');
  document.querySelector('#checkRisk').classList.add('hidden');
  document.querySelector('#complaintBox').classList.add('hidden');
  const research=document.querySelector('#research');
  research.classList.remove('hidden');
  research.open=true;
  research.querySelector('summary').textContent='Faculty evidence: models, thresholds and costs';
}
const payKeys=['PAY_3','PAY_2','PAY_0'];
async function apiFetch(url,options){
  for(let attempt=0;attempt<3;attempt++){
    try{
      const controller=new AbortController();
      const timer=setTimeout(()=>controller.abort(),25000);
      try{return await fetch(url,{...options,signal:controller.signal})}finally{clearTimeout(timer)}
    }catch(error){
      if(attempt===2)throw error;
      document.querySelector('#keyModel').textContent='Waking the server…';
      await new Promise(resolve=>setTimeout(resolve,(attempt+1)*1500));
    }
  }
}
let comparisonProfiles=[];
let displayedThreshold=null;
let savedThreshold=null;

function numberFormat(n){return new Intl.NumberFormat(undefined,{maximumFractionDigits:0}).format(n)}
// Fixed display conversion for this historical-data demonstration, dated 2 Dec 2026.
const INR_PER_TWD=2.81;
const inrFormat=new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR',maximumFractionDigits:2});
function inr(twd){return inrFormat.format(twd*INR_PER_TWD)}

function drawChart(features){const bills=Array.from({length:3},(_,i)=>features[`BILL_AMT${3-i}`]);const pays=Array.from({length:3},(_,i)=>features[`PAY_AMT${3-i}`]);const max=Math.max(1,...bills.map(v=>Math.max(0,v)),...pays);const chart=document.querySelector('#historyChart');chart.replaceChildren();for(let i=0;i<3;i++){const month=document.createElement('div');month.className='chart-month';const bars=document.createElement('div');bars.className='bars';for(const [value,type] of [[Math.max(0,bills[i]),'bill'],[pays[i],'pay']]){const bar=document.createElement('div');bar.className=`bar ${type}`;bar.style.height=`${Math.max(1,value/max*100)}%`;bar.title=`Month ${i+1} ${type}: ${numberFormat(value)}`;bars.append(bar)}const label=document.createElement('div');label.className='month-label';label.textContent=`Month ${i+1}`;const values=document.createElement('div');values.className='month-values';values.textContent=`${numberFormat(bills[i])} / ${numberFormat(pays[i])}`;month.append(bars,label,values);chart.append(month)}chart.setAttribute('aria-label',`Three-month chart. Bills: ${bills.join(', ')}. Payments: ${pays.join(', ')}.`);const late=payKeys.filter(k=>features[k]>0).length;document.querySelector('#lateSummary').textContent=late===0?'No late-payment months appear in this record.':`${late} of the 3 months show repayment delays.`}

function renderComparison(){
  if(!comparisonProfiles.length || displayedThreshold===null)return;
  const target=document.querySelector('#comparisonCards');target.replaceChildren();
  const changed=Math.abs(displayedThreshold-savedThreshold)>1e-9;
  document.querySelector('#comparisonPolicy').textContent=`Review threshold: ${(displayedThreshold*100).toFixed(1)}%${changed?' under the new hypothetical costs':' under the saved project costs'}. Changing the assumed costs can change review flags; model probabilities stay the same.`;
  for(const profile of comparisonProfiles){
    const card=document.createElement('article');card.className='compare-card';
    const heading=document.createElement('h3');heading.textContent=profile.title;
    const delayed=payKeys.filter(key=>profile.features[key]>0).length;
    const bills=[1,2,3].reduce((sum,i)=>sum+profile.features[`BILL_AMT${i}`],0);
    const payments=[1,2,3].reduce((sum,i)=>sum+profile.features[`PAY_AMT${i}`],0);
    const facts=document.createElement('p');facts.className='compare-facts';facts.textContent=`${delayed} of 3 delayed months · Bills ${numberFormat(bills)} · Paid ${numberFormat(payments)}`;
    const probability=document.createElement('strong');probability.className='compare-number';probability.textContent=`${(profile.default_probability*100).toFixed(1)}% model estimate`;
    const track=document.createElement('div');track.className='prob-track';track.setAttribute('role','img');track.setAttribute('aria-label',`Model estimate ${(profile.default_probability*100).toFixed(1)} percent; review threshold ${(displayedThreshold*100).toFixed(1)} percent`);
    const fill=document.createElement('span');fill.className='prob-fill';fill.style.width=`${profile.default_probability*100}%`;
    const marker=document.createElement('i');marker.className='threshold-marker';marker.style.left=`${displayedThreshold*100}%`;track.append(fill,marker);
    const flag=document.createElement('p');flag.className='compare-flag';flag.textContent=profile.default_probability>=displayedThreshold?'Flagged for review':'No review flag';
    card.append(heading,facts,probability,track,flag);target.append(card);
  }
}

async function loadProfiles(){
  try{
    const response=await apiFetch('/demo-profiles');
    if(!response.ok)throw new Error('Examples are unavailable right now. Please try again shortly.');
    const data=await response.json();list.replaceChildren();
    for(const profile of data.profiles){
      const card=document.createElement('article');card.className='profile-card';
      const number=document.createElement('span');number.className='profile-kicker';number.textContent='Historical example';
      const title=document.createElement('h3');title.textContent=profile.title;
      const description=document.createElement('p');description.textContent=profile.summary;
      const button=document.createElement('button');button.className='button primary';button.type='button';button.textContent='View this example';
      button.addEventListener('click',()=>showProfile(profile.profile_id,button));
      card.append(number,title,description,button);list.append(card);
    }
    comparisonProfiles=await Promise.all(data.profiles.map(async profile=>{
      const detail=await apiFetch(`/demo-profiles/${encodeURIComponent(profile.profile_id)}`);
      if(!detail.ok)throw new Error('Comparison is unavailable right now.');
      return detail.json();
    }));
    savedThreshold=comparisonProfiles[0].decision_threshold;
    displayedThreshold=savedThreshold;
    renderComparison();
  }catch(err){list.textContent=err.message;document.querySelector('#comparisonCards').textContent='Comparison is unavailable right now.'}
}
function displayResult(result){
    document.querySelector('#exampleTitle').textContent=result.title;
    document.querySelector('#probability').textContent=`${(result.default_probability*100).toFixed(1)}%`;
    document.querySelector('#decisionText').textContent=result.predicted_class?'The project model would flag this sample for a closer look.':'The project model would not flag this sample for review.';
    document.querySelector('#riskTitle').textContent=result.predicted_class?'A closer look suggested':'No review flag';
    document.querySelector('#riskDescription').textContent=result.predicted_class?'This flag is based on a project rule. Some records that did not default may also be flagged.':'This result does not guarantee that a future payment will be made.';
    document.querySelector('#thresholdText').textContent=`The project review threshold is ${(result.decision_threshold*100).toFixed(1)}%.`;
    const steps=document.querySelector('#nextSteps');steps.replaceChildren();
    const delayed=payKeys.filter(key=>result.features[key]>0).length;
    const advice=delayed?['Check whether any recent payment was late or missed.','Compare the amount due with the amount paid on each statement.','If you need help with a real account, contact your bank directly.']:['Check that the latest statement and payment match.','Keep an eye on upcoming payment dates.','Use your bank’s own account information for any personal decision.'];
    for(const item of advice){const li=document.createElement('li');li.textContent=item;steps.append(li)}
    drawChart(result.features);
    document.querySelector('#results').classList.remove('hidden');
    document.querySelector('#results').scrollIntoView({behavior:'smooth',block:'start'});
}
async function loadSample(url,button){
  const original=button.textContent;button.disabled=true;button.textContent='Loading…';errorBox.classList.add('hidden');
  try{
    const response=await apiFetch(url);
    if(response.status===404)throw new Error('That sample ID was not found. Try S-0001 or load a random sample.');
    if(!response.ok)throw new Error('This sample could not be loaded. Please try again.');
    const result=await response.json();
    if(result.sample_id)document.querySelector('#sampleId').value=result.sample_id;
    displayResult(result);
  }catch(err){errorBox.textContent=err.message;errorBox.classList.remove('hidden')}
  finally{button.disabled=false;button.textContent=original}
}
function showProfile(id,button){return loadSample(`/demo-profiles/${encodeURIComponent(id)}`,button)}
loadProfiles();
document.querySelector('#randomSample').addEventListener('click',event=>loadSample('/demo-records/random',event.currentTarget));
document.querySelector('#sampleLookup').addEventListener('submit',event=>{
  event.preventDefault();
  const id=document.querySelector('#sampleId').value.trim().toUpperCase();
  loadSample(`/demo-records/${encodeURIComponent(id)}`,event.currentTarget.querySelector('button'));
});

async function loadModelInfo(){
  const target=document.querySelector('#modelComparison');
  try{
    const response=await apiFetch('/model-info');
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
    const importance=document.querySelector('#importanceBars');importance.replaceChildren();
    const maximum=Math.max(...data.feature_group_importance.map(item=>Math.max(0,item.pr_auc_drop)),.001);
    for(const item of data.feature_group_importance){
      const row=document.createElement('div');row.className='importance-row';
      const label=document.createElement('span');label.textContent=item.group;
      const track=document.createElement('div');track.className='importance-track';
      const fill=document.createElement('i');fill.style.width=`${Math.max(0,item.pr_auc_drop)/maximum*100}%`;track.append(fill);
      const value=document.createElement('strong');value.textContent=`${(item.pr_auc_drop*100).toFixed(1)} pp`;
      row.append(label,track,value);importance.append(row);
    }
  }catch(err){target.textContent=err.message;document.querySelector('#calibrationSummary').textContent='Probability check unavailable.';document.querySelector('#groupSummary').textContent='';document.querySelector('#importanceBars').textContent='Importance results unavailable.'}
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
    const note=document.createElement('small');note.textContent=`Estimated reduction: ${numberFormat(result.estimated_cost_reduction)} cost units on validation data. The comparison flags above use this new threshold. The selected example result remains under the saved project rule.`;
    output.append(heading,intro,wrap,note);
    displayedThreshold=result.optimal_threshold;renderComparison();
  }catch(err){output.textContent=err.message}finally{button.disabled=false}
});

const dashboard={sweep:[],selected:0};
function addSvg(parent,name,attributes){const node=document.createElementNS('http://www.w3.org/2000/svg',name);for(const [key,value] of Object.entries(attributes))node.setAttribute(key,String(value));parent.append(node);return node}
function renderSweep(){
  const rows=dashboard.sweep;if(!rows.length)return;
  const index=Number(document.querySelector('#thresholdSlider').value),row=rows[index];
  document.querySelector('#sliderValue').textContent=`${index}%`;
  for(const [id,value] of [['liveFp',numberFormat(row.fp)],['liveFn',numberFormat(row.fn)],['liveRecall',`${(row.recall*100).toFixed(1)}%`],['livePrecision',`${(row.precision*100).toFixed(1)}%`],['liveCost',numberFormat(row.business_cost)]])document.querySelector(`#${id}`).textContent=value;
  document.querySelector('#liveMatrix').textContent=`Validation confusion matrix: TN ${numberFormat(row.tn)}, FP ${numberFormat(row.fp)}, FN ${numberFormat(row.fn)}, TP ${numberFormat(row.tp)}. Cost per record: ${row.cost_per_record.toFixed(1)} assumed units.`;
  const svg=document.querySelector('#sweepChart');svg.replaceChildren();
  const left=42,right=610,top=14,bottom=202,maxCount=Math.max(...rows.map(item=>Math.max(item.fp,item.fn)),1),maxCost=Math.max(...rows.map(item=>item.business_cost),1);
  addSvg(svg,'line',{x1:left,y1:bottom,x2:right,y2:bottom,stroke:'#9aaba1'});
  for(const [key,color,max] of [['fp','#337757',maxCount],['fn','#ad6549',maxCount],['business_cost','#426b93',maxCost]]){
    const points=rows.map((item,i)=>`${left+i*(right-left)/100},${bottom-(item[key]/max)*(bottom-top)}`).join(' ');
    addSvg(svg,'polyline',{points,fill:'none',stroke:color,'stroke-width':2.5});
  }
  addSvg(svg,'line',{x1:left+dashboard.selected*(right-left),y1:top,x2:left+dashboard.selected*(right-left),y2:bottom,stroke:'#203b31','stroke-dasharray':'5 5','stroke-width':2});
  addSvg(svg,'line',{x1:left+index*(right-left)/100,y1:top,x2:left+index*(right-left)/100,y2:bottom,stroke:'#8d4b24','stroke-width':2});
  for(const [x,label] of [[left,'0%'],[(left+right)/2,'50%'],[right,'100%']]){const tick=addSvg(svg,'text',{x,y:225,'text-anchor':'middle',fill:'#5e6e63','font-size':12});tick.textContent=label}
}
document.querySelector('#thresholdSlider').addEventListener('input',renderSweep);
async function loadDashboard(){
  try{
    const endpoints=['/api/meta','/api/baselines','/api/threshold/sweep','/api/model/comparison','/api/cost/sensitivity'];
    const responses=await Promise.all(endpoints.map(url=>apiFetch(url)));
    if(responses.some(response=>!response.ok))throw new Error('Analysis is temporarily unavailable.');
    const [meta,baselines,sweep,comparison,sensitivity]=await Promise.all(responses.map(response=>response.json()));
    const chosen=baselines.validation.selected, nobody=baselines.validation.flag_nobody, everybody=baselines.validation.flag_everybody;
    const test=baselines.test_selected, selected=sweep.selected_threshold;
    document.querySelector('#keyModel').textContent=comparison.selected_model;
    document.querySelector('#keyThreshold').textContent=`${(selected*100).toFixed(0)}%`;
    document.querySelector('#keyCost').textContent=chosen.cost_per_record.toFixed(0);
    document.querySelector('#keyMistakes').textContent=`${numberFormat(test.false_positives)} / ${numberFormat(test.false_negatives)}`;
    document.querySelector('#baselineSummary').textContent=`On validation data, the chosen rule costs ${numberFormat(chosen.cost)} assumed units (${chosen.cost_per_record.toFixed(1)} per record). Flag nobody: ${numberFormat(nobody.cost)}; flag everybody: ${numberFormat(everybody.cost)}; use 50%: ${numberFormat(baselines.validation.standard_050.cost)}. Estimated savings versus flag nobody: ${numberFormat(nobody.savings_vs_selected)} (${nobody.savings_percent.toFixed(1)}%). These are estimates under assumed costs.`;
    dashboard.sweep=sweep.rows;dashboard.selected=selected;document.querySelector('#thresholdSlider').value=Math.round(selected*100);renderSweep();
    const tbody=document.querySelector('#modelEvidenceRows');tbody.replaceChildren();
    for(const model of comparison.models){const row=document.createElement('tr');if(model.name===comparison.selected_model)row.className='selected-row';const values=[model.name,`${model.metrics.pr_auc.toFixed(3)} (${model.confidence_intervals.pr_auc.map(v=>v.toFixed(3)).join('–')})`,`${model.metrics.roc_auc.toFixed(3)} (${model.confidence_intervals.roc_auc.map(v=>v.toFixed(3)).join('–')})`,model.metrics.brier_score.toFixed(3),`${(model.metrics.recall*100).toFixed(1)}%`,`${(model.metrics.precision*100).toFixed(1)}%`,numberFormat(model.metrics.business_cost)];for(const value of values){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}tbody.append(row)}
    const difference=comparison.paired_difference;document.querySelector('#modelDifference').textContent=`Selected by minimum validation cost: ${comparison.selected_model}. Paired bootstrap interval for its PR-AUC difference versus ${difference.compared_with}: ${difference.selected_minus_best_pr_auc_ci.map(v=>v.toFixed(3)).join(' to ')} (500 resamples). An interval crossing zero does not establish a ranking difference.`;
    const sensitivityBody=document.querySelector('#sensitivityRows'),chart=document.querySelector('#sensitivityChart');sensitivityBody.replaceChildren();chart.replaceChildren();
    const maxSensitivityCost=Math.max(...sensitivity.rows.map(item=>item.business_cost));
    for(const item of sensitivity.rows){const row=document.createElement('tr');for(const value of [`${item.fn_to_fp_ratio}:1`,`${(item.threshold*100).toFixed(0)}%`,numberFormat(item.false_positives),numberFormat(item.false_negatives),numberFormat(item.business_cost)]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}sensitivityBody.append(row);for(const [labelText,width,className,valueText] of [[`${item.fn_to_fp_ratio}:1 threshold`,item.threshold*100,'threshold',`${(item.threshold*100).toFixed(0)}%`],[`${item.fn_to_fp_ratio}:1 cost`,item.business_cost/maxSensitivityCost*100,'cost',numberFormat(item.business_cost)]]){const bar=document.createElement('div');bar.className='sensitivity-row';const label=document.createElement('span');label.textContent=labelText;const track=document.createElement('div');track.className='sensitivity-track';const fill=document.createElement('i');fill.className=className;fill.style.width=`${width}%`;track.append(fill);const value=document.createElement('strong');value.textContent=valueText;bar.append(label,track,value);chart.append(bar)}}
    document.querySelector('#theoryThreshold').textContent=`For calibrated probabilities, the theoretical threshold under the default costs is ${(meta.assumed_costs.false_positive/(meta.assumed_costs.false_positive+meta.assumed_costs.false_negative)*100).toFixed(1)}%; the observed validation optimum is ${(selected*100).toFixed(0)}%. Sampling variation and calibration can explain a gap.`;
  }catch(error){document.querySelector('#baselineSummary').textContent=`${error.message} Please reload the page.`}
}
loadDashboard();
async function loadReliability(){
  try{
    const responses=await Promise.all(['/api/calibration','/api/fairness'].map(url=>apiFetch(url)));
    if(responses.some(response=>!response.ok))throw new Error('Reliability checks are unavailable.');
    const [calibration,fairness]=await Promise.all(responses.map(response=>response.json()));
    const test=calibration.test;
    document.querySelector('#calibrationEvidence').textContent=`On held-out test records, Brier score is ${test.brier_score.toFixed(3)} versus ${test.training_rate_baseline_brier.toFixed(3)} for giving everyone the training default rate. The ten-band average calibration gap is ${(test.expected_calibration_error*100).toFixed(1)} percentage points. This check does not establish accuracy for today's customers.`;
    const chart=document.querySelector('#calibrationChart');chart.replaceChildren();
    for(const bin of test.bins){const row=document.createElement('div');row.className='calibration-row';const label=document.createElement('span');label.textContent=`${(bin.range[0]*100).toFixed(0)}–${(bin.range[1]*100).toFixed(0)}%`;const bars=document.createElement('div');bars.className='calibration-bars';for(const [value,type] of [[bin.mean_probability,'predicted'],[bin.observed_default_rate,'observed']]){const bar=document.createElement('i');bar.className=type;bar.style.width=`${Math.max(0,Math.min(100,value*100))}%`;bars.append(bar)}const value=document.createElement('small');value.textContent=`${(bin.mean_probability*100).toFixed(0)} / ${(bin.observed_default_rate*100).toFixed(0)}%`;row.append(label,bars,value);chart.append(row)}
    const tbody=document.querySelector('#fairnessRows');tbody.replaceChildren();for(const [category,groups] of Object.entries(fairness.groups)){for(const group of groups){const row=document.createElement('tr');for(const value of [`${category}: ${group.group.replaceAll('_',' ')}`,numberFormat(group.count),group.recall===null?'—':`${(group.recall*100).toFixed(1)}%`,group.false_positive_rate===null?'—':`${(group.false_positive_rate*100).toFixed(1)}%`,`${(group.flag_rate*100).toFixed(1)}%`]){const cell=document.createElement('td');cell.textContent=value;row.append(cell)}tbody.append(row)}}
  }catch(error){document.querySelector('#calibrationEvidence').textContent=error.message}
}
loadReliability();
const publicCostForm=document.querySelector('#publicCostForm');
publicCostForm.addEventListener('submit',async event=>{
  event.preventDefault();const values=Object.fromEntries([...new FormData(publicCostForm)].map(([key,value])=>[key,Number(value)]));const output=document.querySelector('#costEvidenceResult');
  try{const response=await fetch(`/api/cost/optimal?c_fp=${encodeURIComponent(values.false_positive_cost)}&c_fn=${encodeURIComponent(values.false_negative_cost)}`);if(!response.ok)throw new Error('Enter positive costs of at most 100 million units.');const result=await response.json();document.querySelector('#matrixFp').textContent=numberFormat(values.false_positive_cost);document.querySelector('#matrixFn').textContent=numberFormat(values.false_negative_cost);output.textContent=`At these assumptions, the lowest validation cost occurs at ${(result.optimal_threshold*100).toFixed(0)}%. False alarms: ${numberFormat(result.optimized_validation.false_positives)}; missed defaults: ${numberFormat(result.optimized_validation.false_negatives)}; total cost: ${numberFormat(result.optimized_validation.business_cost)} assumed units. Estimated savings versus 50%: ${numberFormat(result.estimated_cost_reduction)}. The deployed decision rule stays unchanged.`;}catch(error){output.textContent=error.message}
});
document.querySelector('#resetCosts').addEventListener('click',()=>{publicCostForm.elements.false_positive_cost.value=2000;publicCostForm.elements.false_negative_cost.value=20000;publicCostForm.requestSubmit()});

const datasetPanel=document.querySelector('#datasetPanel'),manualPanel=document.querySelector('#manualPanel');
const datasetTab=document.querySelector('#chooseDataset'),manualTab=document.querySelector('#chooseManual');
let currentSixResult=null;
function chooseSixOption(manual){
  datasetTab.setAttribute('aria-selected',String(!manual));
  manualTab.setAttribute('aria-selected',String(manual));
  datasetPanel.classList.toggle('hidden',manual);
  manualPanel.classList.toggle('hidden',!manual);
  document.querySelector('#sixMonthError').classList.add('hidden');
  document.querySelector('#sixMonthResult').classList.add('hidden');
}
datasetTab.addEventListener('click',()=>chooseSixOption(false));
manualTab.addEventListener('click',()=>chooseSixOption(true));
const sixMonthFields=document.querySelector('#sixMonthFields');
for(let month=1;month<=6;month++){
  const datasetMonth=7-month;
  const row=document.createElement('div');row.className='six-month-row';
  const heading=document.createElement('h4');heading.textContent=`Month ${month}${month===6?' · most recent':''}`;row.append(heading);
  const fields=document.createElement('div');
  for(const [label,key,min] of [['Bill amount',`BILL_AMT${datasetMonth}`,-1000000000],['Amount paid',`PAY_AMT${datasetMonth}`,0]]){
    const wrapper=document.createElement('label');wrapper.textContent=label+' (₹)';
    const input=document.createElement('input');input.type='number';input.name=key;input.min=String(min);input.max='1000000000';input.step='0.01';input.required=true;
    wrapper.append(input);fields.append(wrapper);
  }
  row.append(fields);sixMonthFields.append(row);
}
function showSixError(message){const target=document.querySelector('#sixMonthError');target.textContent=message;target.classList.remove('hidden')}
function showSixTimeline(features){
  const months=Array.from({length:6},(_,index)=>{const key=6-index;return {bill:Number(features[`BILL_AMT${key}`]),paid:Number(features[`PAY_AMT${key}`])}});
  const limit=Number(features.LIMIT_BAL);
  const scale=Math.max(1,...months.flatMap(month=>[Math.max(0,month.bill),month.paid]));
  const chart=document.querySelector('#sixPaymentChart');chart.replaceChildren();
  for(const [index,month] of months.entries()){
    const group=document.createElement('div');group.className='six-chart-month';
    const bars=document.createElement('div');bars.className='six-chart-bars';
    for(const [kind,amount] of [['bill',month.bill],['paid',month.paid]]){
      const bar=document.createElement('div');bar.className=`six-chart-bar ${kind}`;
      bar.style.height=`${Math.max(2,Math.max(0,amount)/scale*100)}%`;
      bar.title=`Month ${index+1} ${kind}: ${inr(amount)}`;
      bars.append(bar);
    }
    const label=document.createElement('span');label.textContent=`Month ${index+1}`;
    group.append(bars,label);chart.append(group);
  }
  chart.setAttribute('aria-label',months.map((month,index)=>`Month ${index+1}: bill ${inr(month.bill)}, paid ${inr(month.paid)}`).join('. '));
  const observations=[];
  const latest=months[5].bill;
  if(latest>0)observations.push(`The most recent bill is ${Math.round(latest/limit*100)}% of the entered credit limit.`);
  else observations.push('The most recent bill is zero or shows a credit balance.');
  const change=latest-months[0].bill;
  if(change>0)observations.push(`The most recent bill is ${inr(change)} higher than the first month shown.`);
  else if(change<0)observations.push(`The most recent bill is ${inr(-change)} lower than the first month shown.`);
  else observations.push('The first and most recent bills have the same amount.');
  const lowerPayments=months.filter(month=>month.bill>0&&month.paid<month.bill).length;
  observations.push(lowerPayments?`In ${lowerPayments} of six months, the payment shown is lower than the bill shown. This does not indicate whether the minimum due was paid.`:'No month with a positive bill shows a payment lower than that bill.');
  const list=document.querySelector('#sixResultObservations');list.replaceChildren();
  for(const observation of observations){const item=document.createElement('li');item.textContent=observation;list.append(item)}
}
function showSixResult(result,features,title,source,sampleId=null){
  currentSixResult={features:{...features},source,sampleId,reviewEnabled:result.review_enabled};
  document.querySelector('#sixMonthError').classList.add('hidden');
  document.querySelector('#monthEditForm').classList.add('hidden');
  const editNote=document.querySelector('#sixEditNote');
  editNote.textContent=source==='manual'?'You can edit a month here. These entries are not saved.':!result.review_enabled?'Demo review is currently disabled. Correction requests can be recorded, but they will remain pending until a reviewer is enabled.':result.approved_correction_months?.length?`Months ${result.approved_correction_months.join(', ')} include approved demo corrections. The original historical file remains unchanged.`:'For a sample record, Update sends a correction request for demo review. The amount stays unchanged until approval.';
  editNote.classList.toggle('hidden',!editNote.textContent);
  document.querySelector('#sixResultTitle').textContent=title;
  const percentage=result.estimated_default_probability*100;
  document.querySelector('#sixResultProbability').textContent=`${percentage.toFixed(1)}%`;
  const band=percentage<25?'lower':percentage<50?'middle':'higher';
  document.querySelector('#sixMonthResult').dataset.band=band;
  document.querySelector('#riskPointer').style.left=`${Math.min(100,Math.max(0,percentage))}%`;
  document.querySelector('#riskBandText').textContent=`${band[0].toUpperCase()+band.slice(1)} range on this visual scale. These color bands are illustrative, not bank grades.`;
  document.querySelector('#sixResultDecision').textContent='Use this as a general indication, not a decision about a person.';
  document.querySelector('#sixResultThreshold').textContent='A percentage is an estimate, not a guarantee of what will happen next month.';
  const history=document.querySelector('#sixResultHistory');history.replaceChildren();
  const headers=document.createElement('div');headers.className='six-history-row six-history-head';for(const text of ['Month','Bill (INR)','Paid (INR)','Actions']){const span=document.createElement('span');span.textContent=text;headers.append(span)}history.append(headers);
  for(let month=1;month<=6;month++){
    const datasetMonth=7-month;const row=document.createElement('div');row.className='six-history-row';
    for(const value of [`Month ${month}`,inr(features[`BILL_AMT${datasetMonth}`]),inr(features[`PAY_AMT${datasetMonth}`])]){const span=document.createElement('span');span.textContent=value;row.append(span)}
    const actions=document.createElement('div');actions.className='month-actions';
    for(const action of ['Update','Report']){const button=document.createElement('button');button.type='button';button.textContent=action==='Update'&&source==='manual'?'Edit':action;button.setAttribute('aria-label',`${action} Month ${month}`);button.addEventListener('click',()=>action==='Update'?openMonthEdit(month):reportMonth(month));actions.append(button)}
    row.append(actions);history.append(row);
  }
  showSixTimeline(features);
  document.querySelector('#sixMonthResult').classList.remove('hidden');
  document.querySelector('#sixMonthResult').scrollIntoView({behavior:'smooth',block:'start'});
}
document.querySelector('#datasetIdForm').addEventListener('submit',async event=>{
  event.preventDefault();const button=event.currentTarget.querySelector('button');const id=Number(document.querySelector('#datasetId').value);
  if(!Number.isInteger(id)||id<1||id>30000){showSixError('Enter a sample ID from 1 to 30,000.');return}
  button.disabled=true;button.textContent='Checking…';
  try{const response=await apiFetch(`/six-month/by-id/${id}`);if(!response.ok)throw new Error('That sample ID could not be loaded.');const result=await response.json();showSixResult(result,result.features,`Sample record ${id}`,'sample',id)}catch(error){showSixError(error.message)}finally{button.disabled=false;button.textContent='Check this record'}
});
document.querySelector('#printSixSummary').addEventListener('click',()=>window.print());
document.querySelector('#sixMonthForm').addEventListener('submit',async event=>{
  event.preventDefault();const button=event.currentTarget.querySelector('button');
  const features=Object.fromEntries([...new FormData(event.currentTarget)].map(([key,value])=>[key,Number(value)/INR_PER_TWD]));
  button.disabled=true;button.textContent='Estimating…';
  try{const response=await apiFetch('/six-month/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});if(!response.ok)throw new Error('Check the amounts and try again.');const result=await response.json();showSixResult(result,features,'Entered six-month details','manual')}catch(error){showSixError(error.message)}finally{button.disabled=false;button.textContent='Estimate missed-payment chance'}
});
function openMonthEdit(month){
  if(!currentSixResult)return;
  const form=document.querySelector('#monthEditForm'),key=7-month;
  form.dataset.month=String(month);
  const isSample=currentSixResult.source!=='manual';
  document.querySelector('#monthEditTitle').textContent=isSample?`Request a correction for Month ${month}`:`Edit Month ${month}`;
  document.querySelector('#monthEditHelp').textContent=isSample?(currentSixResult.reviewEnabled?'Enter the amounts you believe are correct. A demo reviewer must check the request before this sample view changes. This is not sent to a real bank.':'You can record a correction request, but demo review is currently disabled, so it will stay pending. This is not sent to a real bank.'):'Change these entries to recalculate your estimate. The amounts are not saved.';
  document.querySelector('#correctionReasonLabel').classList.toggle('hidden',!isSample);
  form.elements.reason.required=isSample;
  form.querySelector('button[type=submit]').textContent=isSample?'Send correction request':'Update estimate';
  form.elements.bill.value=(currentSixResult.features[`BILL_AMT${key}`]*INR_PER_TWD).toFixed(2);
  form.elements.paid.value=(currentSixResult.features[`PAY_AMT${key}`]*INR_PER_TWD).toFixed(2);
  document.querySelector('#monthEditError').classList.add('hidden');
  form.classList.remove('hidden');form.scrollIntoView({behavior:'smooth',block:'center'});
  form.elements.bill.focus();
}
document.querySelector('#cancelMonthEdit').addEventListener('click',()=>document.querySelector('#monthEditForm').classList.add('hidden'));
document.querySelector('#monthEditForm').addEventListener('submit',async event=>{
  event.preventDefault();if(!currentSixResult)return;
  const form=event.currentTarget,month=Number(form.dataset.month),key=7-month;
  const features={...currentSixResult.features};
  features[`BILL_AMT${key}`]=Number(form.elements.bill.value)/INR_PER_TWD;
  features[`PAY_AMT${key}`]=Number(form.elements.paid.value)/INR_PER_TWD;
  const button=form.querySelector('button[type=submit]'),error=document.querySelector('#monthEditError');
  const isSample=currentSixResult.source!=='manual',sampleId=currentSixResult.sampleId;
  button.disabled=true;button.textContent=isSample?'Sending…':'Updating…';error.classList.add('hidden');
  try{
    if(isSample){
      const response=await fetch('/correction-requests',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({dataset_id:sampleId,month,proposed_bill_inr:Number(form.elements.bill.value),proposed_paid_inr:Number(form.elements.paid.value),reason:form.elements.reason.value.trim()})});
      if(!response.ok){const detail=(await response.json()).detail;throw new Error(response.status===429?'Too many requests. Please try later.':typeof detail==='string'?detail:'Could not save the request. Check the amounts and reason.')}
      const saved=await response.json();
      document.querySelector('#correctionMessage').textContent=`Request ${saved.reference} was recorded and the displayed amount has not changed. ${currentSixResult.reviewEnabled?'It is pending demo review.':'Demo review is currently disabled, so it will remain pending.'} Save this reference to check its status below.`;
      document.querySelector('#correctionStatusForm').elements.reference.value=saved.reference;
      form.classList.add('hidden');
    }else{
      const response=await apiFetch('/six-month/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});
      if(!response.ok)throw new Error('Check the two amounts and try again.');
      const result=await response.json();
      document.querySelector(`#sixMonthForm [name="BILL_AMT${key}"]`).value=form.elements.bill.value;
      document.querySelector(`#sixMonthForm [name="PAY_AMT${key}"]`).value=form.elements.paid.value;
      showSixResult(result,features,'Entered six-month details','manual');
    }
  }catch(cause){error.textContent=cause.message;error.classList.remove('hidden')}
  finally{button.disabled=false;button.textContent=isSample?'Send correction request':'Update estimate'}
});
document.querySelector('#correctionStatusForm').addEventListener('submit',async event=>{
  event.preventDefault();const reference=event.currentTarget.elements.reference.value.trim().toUpperCase();
  const message=document.querySelector('#correctionStatusMessage');
  try{const response=await fetch(`/correction-requests/${encodeURIComponent(reference)}`);if(!response.ok)throw new Error('Request not found or status unavailable.');const result=await response.json();message.textContent=`${reference}: ${result.status.replace('_',' ')}.${result.reviewer_note?` Reviewer note: ${result.reviewer_note}`:''} ${result.status==='approved'?'Reload the sample ID to see the approved demo correction.':''}`}
  catch(cause){message.textContent=cause.message}
});
function reportMonth(month){
  if(!currentSixResult)return;
  const sampleId=currentSixResult.sampleId;
  document.querySelector('#complaintDetails').open=true;
  const form=document.querySelector('#complaintForm');
  form.querySelector('[value="incorrect_record"]').checked=true;
  form.elements.description.value=sampleId?`Sample record ${sampleId}, Month ${month}: The bill or payment amount looks incorrect. `:`Entered details, Month ${month}: I found an issue with the bill or payment amount. `;
  document.querySelector('#complaintMessage').textContent='';
  document.querySelector('#complaintBox').scrollIntoView({behavior:'smooth',block:'start'});
  form.elements.description.focus();
}
if(location.pathname==='/research'){
  apiFetch('/six-month/model-info').then(response=>{
    if(!response.ok)throw new Error('Six-month results unavailable');
    return response.json();
  }).then(info=>{
    const validation=info.validation_metrics;
    document.querySelector('#sixFacultySummary').textContent=`${info.model_name} was selected from five classifiers by lowest validation business cost. Its review threshold is ${(info.threshold*100).toFixed(0)}%. With assumed false-alarm cost 2,000 and missed-default cost 20,000, validation produced ${numberFormat(validation.false_positives)} false alarms and ${numberFormat(validation.false_negatives)} missed defaults, costing ${numberFormat(validation.business_cost)} assumed units. Validation PR-AUC was ${validation.pr_auc.toFixed(3)}; held-out test PR-AUC was ${info.test_metrics.pr_auc.toFixed(3)}. The threshold was frozen before test evaluation.`;
  }).catch(error=>{document.querySelector('#sixFacultySummary').textContent=error.message});
}
document.querySelector('#complaintForm').addEventListener('submit',async event=>{
  event.preventDefault();
  const form=event.currentTarget;
  const button=form.querySelector('button[type=submit]');
  const message=document.querySelector('#complaintMessage');
  const issue=form.elements.issue_type.value;
  const description=form.elements.description.value.trim();
  message.textContent='';message.className='complaint-message';
  if(!issue||description.length<15){message.textContent='Choose an issue and describe it in at least 15 characters.';message.classList.add('error');return}
  button.disabled=true;button.textContent='Submitting…';
  try{
    // Do not retry a submission: a lost response could otherwise create duplicates.
    const response=await fetch('/complaints',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({issue_type:issue,description})});
    if(!response.ok){
      if(response.status===429)throw new Error('Too many submissions. Please try again later.');
      if(response.status===503)throw new Error('Complaint storage is unavailable right now. Please try again later.');
      throw new Error('Check your description and try again.');
    }
    const result=await response.json();
    message.textContent=`Complaint received. Your reference is ${result.reference}. Please keep it for your records.`;
    message.classList.add('success');form.reset();
  }catch(error){message.textContent=error.message;message.classList.add('error')}
  finally{button.disabled=false;button.textContent='Submit complaint'}
});
