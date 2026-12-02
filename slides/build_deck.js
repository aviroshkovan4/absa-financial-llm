// Final presentation deck — mapped to the course rubric (5 sections + title + 1 extra)
const pptxgen = require("pptxgenjs");
const path = require("path");
const FIG = path.join(__dirname, "..", "results", "figures");

const DARK="0F2238",NAVY="1B3A5B",TEAL="1C9AA8",MINT="33C2A6",CORAL="E08A5B",
      INK="1F2D3D",MUTED="64748B",WHITE="FFFFFF",ICE="EAF1F6",TEALTINT="E5F3F1",
      AMBERT="FBF1EA",LINEGRAY="D8E2EC";
const HEAD="Cambria",BODY="Calibri";
const pres=new pptxgen();
pres.layout="LAYOUT_WIDE"; pres.author="Avi Roshkovan";
pres.title="Synthetic Financial Articles for ABSA Using LLMs";
const W=13.33,H=7.5,M=0.7;
const shadow=()=>({type:"outer",color:"0F2238",blur:7,offset:3,angle:90,opacity:0.12});
function kicker(s,t,col=TEAL){s.addText(t.toUpperCase(),{x:M,y:0.4,w:W-2*M,h:0.32,fontFace:BODY,fontSize:13,bold:true,color:col,charSpacing:2.5,margin:0});}
function title(s,t){s.addText(t,{x:M,y:0.74,w:W-2*M,h:0.8,fontFace:HEAD,fontSize:27,bold:true,color:NAVY,margin:0});}
function header(s,k,t,col){kicker(s,k,col);title(s,t);}
function img(s,file,ratio,bx,by,bw,bh,frame=true){let w=bw,h=bw/ratio;if(h>bh){h=bh;w=bh*ratio;}const x=bx+(bw-w)/2,y=by+(bh-h)/2;if(frame)s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x:x-0.1,y:y-0.1,w:w+0.2,h:h+0.2,fill:{color:WHITE},line:{color:LINEGRAY,width:1},rectRadius:0.05,shadow:shadow()});s.addImage({path:path.join(FIG,file),x,y,w,h});}
function numCircle(s,n,x,y,d=0.46,fill=TEAL){s.addShape(pres.shapes.OVAL,{x,y,w:d,h:d,fill:{color:fill}});s.addText(String(n),{x,y,w:d,h:d,align:"center",valign:"middle",fontFace:HEAD,fontSize:16,bold:true,color:WHITE,margin:0});}
function card(s,x,y,w,h,fill=ICE){s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x,y,w,h,fill:{color:fill},line:{color:LINEGRAY,width:1},rectRadius:0.07,shadow:shadow()});}

// ============ TITLE ============
let s=pres.addSlide(); s.background={color:DARK};
s.addText("MSc · GENERATIVE AI   ·   FINAL PRESENTATION",{x:M,y:1.2,w:W-2*M,h:0.35,fontFace:BODY,fontSize:13,bold:true,color:MINT,charSpacing:3,margin:0});
s.addText("Synthetic Financial Articles for\nAspect-Based Sentiment Analysis",{x:M,y:1.7,w:W-2*M,h:1.9,fontFace:HEAD,fontSize:40,bold:true,color:WHITE,lineSpacingMultiple:1.02,margin:0});
s.addText("Using Large Language Models",{x:M,y:3.55,w:W-2*M,h:0.7,fontFace:HEAD,fontSize:27,italic:true,color:"9FC7D6",margin:0});
const aspects=["Revenue","Growth","Profitability","Management","Guidance","Risk"]; let cx=M;
aspects.forEach(a=>{const cw=0.42+a.length*0.105;s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x:cx,y:4.7,w:cw,h:0.5,fill:{color:"16314C"},line:{color:TEAL,width:1},rectRadius:0.25});s.addText(a,{x:cx,y:4.7,w:cw,h:0.5,align:"center",valign:"middle",fontFace:BODY,fontSize:12.5,bold:true,color:"BFE0E8",margin:0});cx+=cw+0.22;});
s.addText("Avi Roshkovan",{x:M,y:5.75,w:W-2*M,h:0.5,fontFace:HEAD,fontSize:20,bold:true,color:WHITE,margin:0});
s.addNotes("This project asks whether LLM-generated financial articles can support aspect-based sentiment analysis: instead of one label per article, six scores, one per business aspect.");

// ============ SLIDE 1: REVIEW & REFINE PROJECT DEFINITION ============
s=pres.addSlide(); s.background={color:WHITE};
header(s,"Slide 1 · Review & refine project definition","Aspect-based financial sentiment — what & why");
s.addText("Aspect-labelled financial data is scarce, and a single sentiment label is too coarse — revenue can rise while risk worsens. LLMs can both write realistic financial text and label it.",{x:M,y:1.5,w:W-2*M,h:0.55,fontFace:BODY,fontSize:14.5,color:INK,margin:0});
s.addText("Task definition:  read a financial article, return six continuous scores in [-1, +1]",{x:M,y:2.15,w:W-2*M,h:0.4,fontFace:HEAD,fontSize:15,bold:true,color:NAVY,margin:0});
const ex=[["Revenue","+0.9",MINT],["Growth","+0.8",MINT],["Profitability","-0.2",CORAL],["Management","+0.6",MINT],["Guidance","+0.7",MINT],["Risk","-0.4",CORAL]];
const stripW=(W-2*M-5*0.18)/6; let exx=M;
ex.forEach(([a,v,col])=>{s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x:exx,y:2.65,w:stripW,h:0.82,fill:{color:ICE},line:{color:LINEGRAY,width:1},rectRadius:0.06});s.addText(a,{x:exx+0.03,y:2.72,w:stripW-0.06,h:0.3,align:"center",fontFace:BODY,fontSize:11.5,color:NAVY,margin:0});s.addText(v,{x:exx+0.03,y:3.0,w:stripW-0.06,h:0.4,align:"center",fontFace:HEAD,fontSize:18,bold:true,color:col,margin:0});exx+=stripW+0.18;});
// Models / Data / Metrics review
const rev=[["Models","Generator: an LLM-authored sentence bank assembled into labelled articles. Scorer: an LLM (Claude) scoring blind, zero-shot. GPT versions of both are implemented.",TEAL],["Data","7,000 synthetic articles — 5,000 / 1,000 / 1,000 train·val·test, 5 writing styles, faithful labels.",NAVY],["Metrics","MAE, RMSE and R² per aspect, plus macro (aspect-averaged) MAE / RMSE / R².","3E6B57"]];
const rcw=(W-2*M-2*0.4)/3; let rcx=M;
rev.forEach(([h,d,col])=>{card(s,rcx,3.85,rcw,2.5,ICE);s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x:rcx+0.3,y:4.1,w:1.85,h:0.5,fill:{color:col},rectRadius:0.1});s.addText(h.toUpperCase(),{x:rcx+0.3,y:4.1,w:1.85,h:0.5,align:"center",valign:"middle",fontFace:BODY,fontSize:13,bold:true,color:WHITE,charSpacing:1,margin:0});s.addText(d,{x:rcx+0.3,y:4.8,w:rcw-0.6,h:1.4,fontFace:BODY,fontSize:13.5,color:INK,lineSpacingMultiple:1.08,margin:0});rcx+=rcw+0.4;});
s.addNotes("Labelled aspect-level financial data is scarce, and one overall label hides that, for example, revenue can rise while risk worsens. The task: read an article and return six scores between -1 and +1. The generator writes labelled articles; the scorer predicts the six scores; we measure MAE, RMSE and R-squared per aspect.");

// ============ SLIDE 2: ACHIEVEMENTS & NOVELTY ============
s=pres.addSlide(); s.background={color:WHITE};
header(s,"Slide 2 · Project achievements & novelty","What we achieved — and what is new");
const ach=[["End-to-end pipeline","A reproducible generate → score → evaluate system, runnable with one command."],["A labelled corpus","7,000 synthetic financial articles spanning the full sentiment range, balanced over 5 styles."],["A working LLM scorer","Recovers all six aspects at avg MAE 0.12 / R² 0.85 (blind, n = 30) — 2.8× lower error than a trivial baseline."]];
const nov=[["Aspect-level, not one label","Six separate financial dimensions instead of a single positive/negative verdict."],["Two-LLM design","One LLM generates labelled data; a second scores it — evaluated blind against held-out labels."],["Faithful, controllable labels","Labels match the prose by construction — coverage and balance that free-form sampling can't guarantee."]];
const colW=(W-2*M-0.5)/2;
s.addText("ACHIEVEMENTS",{x:M,y:1.6,w:colW,h:0.35,fontFace:BODY,fontSize:13,bold:true,color:TEAL,charSpacing:1.5,margin:0});
s.addText("NOVELTY",{x:M+colW+0.5,y:1.6,w:colW,h:0.35,fontFace:BODY,fontSize:13,bold:true,color:CORAL,charSpacing:1.5,margin:0});
let ay=2.05;
ach.forEach(([h,d],i)=>{numCircle(s,i+1,M,ay,0.46,TEAL);s.addText(h,{x:M+0.66,y:ay-0.06,w:colW-0.7,h:0.4,fontFace:HEAD,fontSize:16,bold:true,color:NAVY,margin:0});s.addText(d,{x:M+0.66,y:ay+0.36,w:colW-0.7,h:0.85,fontFace:BODY,fontSize:13,color:INK,lineSpacingMultiple:1.05,margin:0});ay+=1.5;});
let ny=2.05; const nx=M+colW+0.5;
nov.forEach(([h,d],i)=>{numCircle(s,i+1,nx,ny,0.46,CORAL);s.addText(h,{x:nx+0.66,y:ny-0.06,w:colW-0.7,h:0.4,fontFace:HEAD,fontSize:16,bold:true,color:NAVY,margin:0});s.addText(d,{x:nx+0.66,y:ny+0.36,w:colW-0.7,h:0.85,fontFace:BODY,fontSize:13,color:INK,lineSpacingMultiple:1.05,margin:0});ny+=1.5;});
s.addNotes("We built a reproducible pipeline and a 7,000-article labelled corpus. Blind scoring on 30 held-out articles reached an average MAE of 0.12, against 0.34 for a trivial baseline that always predicts zero. What is new: aspect-level scoring, the two-role LLM design, and labels that match the text by construction.");

// ============ SLIDE 3: METHODOLOGY ============
s=pres.addSlide(); s.background={color:WHITE};
header(s,"Slide 3 · Review methodology","What we did — and how we kept it rigorous");
const boxes=[["1 · Generate","Correlated latent profiles drive sentence choice across 5 styles; near-duplicates removed; labels are faithful by construction.",TEAL],["2 · Score","An LLM reads each article and returns six scores. Reported run: zero-shot, blind to the labels, 30 held-out test articles. GPT zero-/few-shot scorer implemented in code.",NAVY],["3 · Evaluate","Predictions vs held-out labels: MAE / RMSE / R² per aspect + macro average, a bootstrap 95% CI, and a trivial predict-0 baseline.","3E6B57"]];
const bw=(W-2*M-2*0.45)/3; let bx=M; const cxs=[];
boxes.forEach(([name,desc,col])=>{card(s,bx,1.75,bw,2.45,WHITE);s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x:bx+0.3,y:2.0,w:bw-0.6,h:0.5,fill:{color:col},rectRadius:0.08});s.addText(name.toUpperCase(),{x:bx+0.3,y:2.0,w:bw-0.6,h:0.5,align:"center",valign:"middle",fontFace:BODY,fontSize:13,bold:true,color:WHITE,charSpacing:1,margin:0});s.addText(desc,{x:bx+0.3,y:2.65,w:bw-0.6,h:1.45,fontFace:BODY,fontSize:13,color:INK,lineSpacingMultiple:1.08,margin:0});cxs.push(bx+bw);bx+=bw+0.45;});
for(let i=0;i<2;i++)s.addText("→",{x:cxs[i]+0.45/2-0.3,y:1.75+2.45/2-0.4,w:0.6,h:0.8,align:"center",valign:"middle",fontFace:BODY,fontSize:34,bold:true,color:TEAL,margin:0});
// quality measures
s.addText("EFFORT FOR HIGH-QUALITY RESULTS",{x:M,y:4.5,w:W-2*M,h:0.35,fontFace:BODY,fontSize:13,bold:true,color:NAVY,charSpacing:1.5,margin:0});
const qual=[["Blind scoring","predictions made without seeing labels"],["De-dup + filters","unique articles, minimum length enforced"],["Reproducible","fixed seeds, temp 0, cached predictions"],["Risk sign handled","+1 = low risk, -1 = high risk, made explicit"]];
const qw=(W-2*M-3*0.3)/4; let qx=M;
qual.forEach(([h,d])=>{card(s,qx,4.9,qw,1.45,ICE);s.addText(h,{x:qx+0.2,y:5.05,w:qw-0.4,h:0.4,fontFace:HEAD,fontSize:14,bold:true,color:TEAL,margin:0});s.addText(d,{x:qx+0.2,y:5.5,w:qw-0.4,h:0.75,fontFace:BODY,fontSize:11.5,color:INK,lineSpacingMultiple:1.05,margin:0});qx+=qw+0.3;});
s.addNotes("Generation samples a correlated sentiment profile and assembles sentences that express it, in five writing styles. The scorer read each test article without seeing its labels and returned six scores. Evaluation compares predictions with the held-out labels, with a bootstrap confidence interval and a baseline. Quality measures: blind scoring, de-duplication, fixed seeds, and an explicit sign convention for risk.");

// ============ SLIDE 4: RESULTS ============
s=pres.addSlide(); s.background={color:WHITE};
header(s,"Slide 4 · Results","The scorer recovers all six aspects");
const minis=[["0.12","avg MAE",TEAL],["0.85","avg R²",TEAL],["0.34","baseline MAE (predict 0)",MUTED]];
let mx=M; const mw=(5.6-2*0.2)/3;
minis.forEach(([v,l,col])=>{s.addShape(pres.shapes.ROUNDED_RECTANGLE,{x:mx,y:1.5,w:mw,h:0.85,fill:{color:TEALTINT},line:{color:LINEGRAY,width:1},rectRadius:0.08});s.addText(v,{x:mx,y:1.52,w:mw,h:0.48,align:"center",valign:"middle",fontFace:HEAD,fontSize:22,bold:true,color:col,margin:0});s.addText(l,{x:mx+0.05,y:1.98,w:mw-0.1,h:0.32,align:"center",valign:"middle",fontFace:BODY,fontSize:10,bold:true,color:NAVY,margin:0});mx+=mw+0.2;});
const hdr=(t)=>({text:t,options:{fill:{color:NAVY},color:WHITE,bold:true,fontFace:BODY,fontSize:12.5,align:"center",valign:"middle"}});
const cell=(t,c=INK,b=false)=>({text:t,options:{color:c,bold:b,fontFace:BODY,fontSize:12.5,align:"center",valign:"middle"}});
const rows=[[hdr("Aspect"),hdr("MAE"),hdr("RMSE"),hdr("R²")],[cell("Revenue"),cell("0.109"),cell("0.139"),cell("0.85")],[cell("Growth"),cell("0.113"),cell("0.137"),cell("0.89")],[cell("Profitability"),cell("0.097",MINT,true),cell("0.112"),cell("0.94",MINT,true)],[cell("Management"),cell("0.140",CORAL,true),cell("0.178"),cell("0.78",CORAL,true)],[cell("Guidance"),cell("0.104"),cell("0.134"),cell("0.90")],[cell("Risk"),cell("0.160",CORAL,true),cell("0.217"),cell("0.74",CORAL,true)],[{text:"Average",options:{fill:{color:ICE},bold:true,fontFace:BODY,fontSize:12.5,align:"center",valign:"middle",color:NAVY}},cell("0.121",NAVY,true),cell("0.153",NAVY,true),cell("0.85",NAVY,true)]];
s.addTable(rows,{x:M,y:2.5,w:5.6,colW:[2.0,1.2,1.2,1.2],rowH:0.4,border:{pt:0.5,color:LINEGRAY},valign:"middle"});
s.addText("Blind zero-shot scoring, n = 30 held-out articles. 95% CI for avg MAE: 0.105–0.138. Green = best · Orange = hardest.",{x:M,y:6.05,w:5.6,h:0.35,fontFace:BODY,fontSize:11.5,italic:true,color:MUTED,margin:0});
img(s,"results_scatter_claude_selfscored.png",1.675,6.7,2.25,W-M-6.7,4.3);
s.addText("Predicted vs actual — points hug the diagonal across all six aspects.",{x:6.7,y:6.55,w:W-M-6.7,h:0.35,align:"center",fontFace:BODY,fontSize:11.5,italic:true,color:MUTED,margin:0});
s.addNotes("Average MAE 0.12 with a 95% confidence interval of 0.105 to 0.138, average R-squared 0.85, versus 0.34 MAE for the always-zero baseline. Profitability is the easiest aspect (MAE 0.097); risk (0.160) and management (0.140) are the hardest. The scatter shows predictions close to the diagonal for every aspect.");

// ============ SLIDE 4 (CONT.): RESULTS — WHERE IT STRUGGLES ============
s=pres.addSlide(); s.background={color:WHITE};
header(s,"Slide 4 · Results (cont.)","Where it works — and where it struggles");
img(s,"results_error_dist_claude_selfscored.png",1.883,M,1.6,7.2,3.5);
const errpts=[["Numeric aspects win","Revenue, profitability and guidance carry explicit figures and direction words."],["Management is noisy","Tone is spread across sentences and can conflict within one article."],["Risk has a slight bias","Inverted sign + mixed cues: predictions run high by +0.09 on average."]];
let ey=1.75; const epx=8.1,ew=W-M-epx;
errpts.forEach(([h,d],i)=>{numCircle(s,i+1,epx,ey,0.42,(i===1||i===2)?CORAL:TEAL);s.addText(h,{x:epx+0.6,y:ey-0.05,w:ew-0.6,h:0.4,fontFace:HEAD,fontSize:15,bold:true,color:NAVY,margin:0});s.addText(d,{x:epx+0.6,y:ey+0.33,w:ew-0.6,h:0.85,fontFace:BODY,fontSize:12.5,color:INK,lineSpacingMultiple:1.05,margin:0});ey+=1.25;});
img(s,"results_aspect_heatmap_MAE.png",2.956,M,5.35,W-2*M,1.75);
s.addText("Per-aspect MAE — the darkest cells (Risk, Management) are the open challenge.",{x:M,y:7.1,w:W-2*M,h:0.3,align:"center",fontFace:BODY,fontSize:11,italic:true,color:MUTED,margin:0});
s.addNotes("Errors are smallest where articles state explicit figures and directions: revenue, profitability, guidance. Management tone is spread across sentences. Risk predictions run high by about 0.09 on average, partly because a positive risk score means low risk, which inverts the usual reading.");

// ============ SLIDE 5: CONCLUSION ============
s=pres.addSlide(); s.background={color:DARK};
kicker(s,"Slide 5 · Conclusion","CADCEC");
s.addText("On synthetic financial text, an LLM recovers six\naspect sentiments well — with clear weak spots.",{x:M,y:0.95,w:W-2*M,h:1.5,fontFace:HEAD,fontSize:30,bold:true,color:WHITE,lineSpacingMultiple:1.04,margin:0});
const concl=[["Did we achieve the goal?","Largely. A 7,000-article labelled corpus and an end-to-end pipeline were built; blind LLM scoring recovers all six aspects (MAE 0.12 vs 0.34 baseline). Experiments B and C are implemented but not yet run on a real scorer."],["What we'd do differently","Generate each article with an LLM rather than a sentence bank for richer language; score the full 1,000-article test set; use a scorer from a different model family to reduce self-consistency."],["Future experiments","Run B and C · real-filing transfer · FinBERT & TF-IDF baselines · human calibration."]];
let cy=2.7;
concl.forEach(([h,d],i)=>{numCircle(s,i+1,M,cy,0.5,MINT);s.addText([{text:h+"  —  ",options:{bold:true,color:MINT}},{text:d,options:{color:"DCE9F2"}}],{x:M+0.72,y:cy-0.05,w:W-2*M-0.8,h:0.95,valign:"top",fontFace:BODY,fontSize:15,lineSpacingMultiple:1.06,margin:0});cy+=1.1;});
s.addText("Thank you  ·  Questions?",{x:M,y:6.5,w:W-2*M,h:0.5,fontFace:HEAD,fontSize:20,bold:true,italic:true,color:MINT,margin:0});
s.addNotes("The goal was largely met: the corpus, the pipeline and a blind evaluation that clearly beats the baseline. Experiments B and C are implemented but not yet run on a real scorer. Next time: generate each article with an LLM for richer language, score the full 1,000-article test set, and use a scorer from a different model family to reduce self-consistency.");

pres.writeFile({fileName:path.join(__dirname,"Final_Presentation.pptx")}).then(f=>console.log("WROTE",f));
