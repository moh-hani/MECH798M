import re
t=open('lab/template_pres2.html').read()
eng=open('lab/engine_pres2.js').read()
old="COL={cfd:'#13293D',mlp96:'#355F8D',pinn96:'#037E80',psi:'#7B4FA0'}"
assert old in eng
eng=eng.replace(old,"COL={cfd:'#1B2430',mlp96:'#2F6DB5',pinn96:'#12877A',psi:'#7A4FB0'}")
deck=open('lab/deck_pres2.js').read()
pay=open('lab/payload_pres2.json').read()
out=t.replace('/*ENGINE*/',eng).replace('/*DECK*/',deck).replace('/*PAYLOAD*/',pay)
open('lab/CFD_PINN_Presentation_v2.html','w').write(out)
print(len(out)/1e6,'MB')
