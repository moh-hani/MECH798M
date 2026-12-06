from pathlib import Path
import json
import argparse
p=argparse.ArgumentParser()
p.add_argument('--nx',type=int,default=40)
p.add_argument('--root',default='cases')
p.add_argument('--campaign',choices=['mesh','expanded'],default='expanded')
p.add_argument('--interval',type=float,default=1)
a=p.parse_args()
assert a.nx>=10
def write(path,body,cls='dictionary'):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('FoamFile\n{\n version 2.0;\n format ascii;\n class '+cls+';\n object '+path.name+';\n}\n'+body+'\n')
cases=[(1.0,'mesh'),(1.5,'regression')] if a.campaign=='mesh' else [(h,'train') for h in (.7,.8,.85,.95,1.,1.05,1.15,1.2,1.25,1.3)]+[(h,'validation') for h in (.9,1.1,1.35)]+[(1.5,'regression'),(1.6,'test'),(1.8,'test')]
for h,split in cases:
    c=Path(a.root)/f'AR_{h:g}'
    if c.exists(): raise SystemExit(f'Existing case: {c}; choose a new --root to avoid overwriting.')
    n=a.nx; ny=n; dt=min(.002, .35*min(1/n,h/ny), .15*min(1/n,h/ny)**2/.01)
    # Choose a timestep dividing one second exactly.
    import math
    dt=1/math.ceil(1/dt)
    w=lambda f,b,cls='dictionary':write(c/f,b,cls)
    w('system/blockMeshDict',f'''convertToMeters 1;
vertices ((0 0 0)(1 0 0)(1 {h} 0)(0 {h} 0)(0 0 0.01)(1 0 0.01)(1 {h} 0.01)(0 {h} 0.01));
blocks (hex (0 1 2 3 4 5 6 7) ({n} {ny} 1) simpleGrading (1 1 1));
edges ();
boundary
(
 lid {{ type wall; faces ((3 7 6 2)); }}
 walls {{ type wall; faces ((0 4 7 3)(1 2 6 5)(0 1 5 4)); }}
 frontAndBack {{ type empty; faces ((0 3 2 1)(4 5 6 7)); }}
);
mergePatchPairs ();''')
    w('0/U','''dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
 lid { type fixedValue; value uniform (1 0 0); }
 walls { type fixedValue; value uniform (0 0 0); }
 frontAndBack { type empty; }
}''','volVectorField')
    w('0/p','''dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField { lid { type zeroGradient; } walls { type zeroGradient; } frontAndBack { type empty; } }''','volScalarField')
    w('constant/transportProperties','nu [0 2 -1 0 0 0 0] 0.01;')
    w('system/controlDict',f'''application icoFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 100;
deltaT {dt:.16g};
writeControl runTime;
writeInterval {a.interval};
purgeWrite 0;
writeFormat ascii;
writePrecision 12;
writeCompression off;
timeFormat general;
timePrecision 10;
runTimeModifiable false;''')
    w('system/fvSchemes','''ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }''')
    w('system/fvSolution','''solvers
{
 p { solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0; }
 pFinal { solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0; }
 U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0; }
}
PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }''')
    (c/'case.json').write_text(json.dumps(dict(H=h,W=1,split=split,nx=n,ny=ny,nu=.01,lid=1,Re=100,dt=dt),indent=2))
    (c/'cavity.foam').touch()
