const list=document.querySelector('#profileList');
const errorBox=document.querySelector('#profileError');
const payKeys=['PAY_3','PAY_2','PAY_0'];
let comparisonProfiles=[];
let displayedThreshold=null;
let savedThreshold=null;

function numberFormat(n){return new Intl.NumberFormat(undefined,{maximumFractionDigits:0}).format(n)}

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
    const response=await fetch('/demo-profiles');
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
      const detail=await fetch(`/demo-profiles/${encodeURIComponent(profile.profile_id)}`);
      if(!detail.ok)throw new Error('Comparison is unavailable right now.');
      return detail.json();
    }));
    savedThreshold=comparisonProfiles[0].decision_threshold;
    displayedThreshold=savedThreshold;
    renderComparison();
  }catch(err){if(!list.children.length)list.textContent=err.message;document.querySelector('#comparisonCards').textContent='Comparison is unavailable right now.'}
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
    const response=await fetch(url);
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
