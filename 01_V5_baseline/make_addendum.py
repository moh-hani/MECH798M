from pathlib import Path
import pandas as pd
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
p=Path(__file__).parent;s=pd.read_csv(p/'summary_metrics.csv');f=pd.read_csv(p/'fine160_regression.csv')
styles=getSampleStyleSheet(); styles['Normal'].fontSize=10.5;styles['Normal'].leading=15
story=[]
def P(t):story.append(Paragraph(t,styles['Normal']));story.append(Spacer(1,8))
def H(t):story.append(Paragraph(t,styles['Heading2']))
def T(r,w):
 t=Table(r,colWidths=w);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#183b55')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eaf0f5'),colors.white]),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]));story.append(t);story.append(Spacer(1,10))
story.append(Paragraph('V5 refined CFD and physics informed neural network results',styles['Title']))
P('Rami Hassbini | MECH 798M | 30 November 2026')
H('Abstract')
P('Sixteen 80 × 80 OpenFOAM cavity simulations at Re=100 yielded 102,400 final-state records. A matched MLP and full-momentum physics-informed neural network were trained across three paired random seeds. Independent geometry tests at H/W=1.6 and 1.8 show lower mean vector RMSE for the PINN by 14.2% and 10.7%, respectively. The previously examined H/W=1.5 regression geometry also has lower error; evaluation against a 160 × 160 CFD reference confirms approximate generalization at higher spatial sampling resolution. Corner errors and seed variability remain significant.')
H('1 Dataset and numerical verification')
P('All 16 80-grid cases passed temporal convergence at 100 s. Mesh sensitivity tests on H/W=1.0 and 1.5 found 80-to-160 relative L2 differences of 2.43% and 2.96% on the coarse cell-center evaluation grid. The 80-grid choice is a practical training compromise, not proof of mesh independence. The physical model is a closed laminar cavity with viscosity 0.01 m²/s and lid speed 1 m/s, not realistic atmospheric air.')
T([['Split','Geometries','Records'],['Training','0.7, .8, .85, .95, 1, 1.05, 1.15, 1.2, 1.25, 1.3','64,000'],['Validation','0.9, 1.1, 1.35','19,200'],['Regression','1.5','6,400'],['Independent test','1.6, 1.8','12,800']],[90,310,90])
H('2 Methodology')
P('Both models use three 64-unit tanh hidden layers and a three-output head (u,v, kinematic pressure); the MLP pressure head is unused. Inputs are scaled physical coordinates and aspect ratio. Each seed uses 6,000 Adam updates with paired supervised batches of 256 and validation-only checkpoint selection. PINN constraints: continuity 0.01, wall 0.1, steady momentum 0.005, training vorticity 0.002, pressure gauge 0.0001, and unit-weight velocity data. Independent collocation is biased toward lower corners; centered spatial differences use h=0.002 m. All training is in NumPy; MATLAB evaluation code loads the frozen weights.')
story.append(PageBreak())
H('3 Quantitative results across three seeds')
r=[['H/W','Model','Vector RMSE ± SD','Corner RMSE ± SD','Relative L2']]
for _,a in s.iterrows():r.append([f'{a.H_W:g}',a.model,f'{a.vector_rmse_mean:.5f} ± {a.vector_rmse_std:.5f}',f'{a.corner_rmse_mean:.5f} ± {a.corner_rmse_std:.5f}',f'{a.relative_l2_mean:.2f}%'])
T(r,[50,60,145,145,90])
P('RMSE in m/s; SD is sample standard deviation across three seeds. The corner mask is the bottom quarter of cavity height and outer quarters of width. H/W=1.5 is regression, not independent testing.')
story.append(Image(str(p/'Comparison_AR1.5.png'),width=380,height=342))
P('H/W=1.5 regression comparison, seed 0.')
story.append(PageBreak())
for ar in [1.6,1.8]:
 H(f'4 Independent geometry comparison H/W = {ar:g}')
 story.append(Image(str(p/f'Comparison_AR{ar:g}.png'),width=440,height=396))
 P('Seed 0 illustration, fixed beforehand; shared speed scales within each row. The lower region uses a narrower scale to reveal secondary circulation. The full three-seed results are in the table.')
 story.append(Image(str(p/f'Profiles_AR{ar:g}.png'),width=440,height=195.5))
 P('Horizontal and vertical centerline velocities sampled from the corresponding cell centers.')
 story.append(PageBreak())
H('5 Fine-grid regression and computational performance')
r=[['Model','25,600-point RMSE (m/s)','Relative L2','Inference (ms)']]
for name,g in f.groupby('model'):r.append([name,f'{g.vector_rmse.mean():.5f} ± {g.vector_rmse.std():.5f}',f'{g.relative_l2_pct.mean():.2f}%',f'{g.inference_ms.mean():.2f}'])
T(r,[65,190,105,130])
P('The frozen V5 models were evaluated at the existing 160 × 160 H/W=1.5 reference without retraining. On 6,400 coordinates, inference takes approximately 5–6 ms in the analysis environment. The user’s OpenFOAM fine-mesh run took 7,360 s on a different computer; dividing these timings would not establish a fair speedup. The supplied MATLAB script measures inference on the same computer; compare with corresponding OpenFOAM logs and disclose the offline CFD and training costs.')
H('6 Discussion and conclusion')
P('The PINN improves average global velocity error relative to its paired MLP baseline at both independent test geometries. Mean corner errors are also lower, but variability is considerable, and individual seeds may be worse. H/W=1.8 remains challenging (relative vector L2 about 38%). Thus the method supports rapid approximate geometry extrapolation, not exact secondary-vortex recovery. Mesh sensitivity and the independent benchmark against published square-cavity profiles should be completed before engineering deployment. No transient claim is made for V5; the separate V4 model used sparse physical-time observations.')
H('Reproducibility')
P('The package includes the 102,400 CFD records, convergence checks, all three seed weights, full predictions and metrics, comparison and error plots, animations, Python training and MATLAB evaluation scripts. Animations represent tracers through steady fields, not physical transient CFD.')
def footer(c,d):c.setFont('Helvetica',9);c.drawString(50,27,'MECH 798M | V5 research update');c.drawRightString(545,27,str(d.page))
SimpleDocTemplate(str(p/'V5_Research_Update.pdf'),pagesize=(595,842),leftMargin=50,rightMargin=50,topMargin=38,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
