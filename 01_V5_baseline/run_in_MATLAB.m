% MATLAB evaluation of frozen V5 seed-0 weights. Run in extracted folder.
T=readtable('snapshots.csv'); T=T(ismember(T.H_W,[1.5,1.6,1.8]),:);
S=load('seed0/V5_PINN.mat'); M=load('seed0/V5_MLP.mat');
for ar=[1.5,1.6,1.8]
 Q=T(abs(T.H_W-ar)<1e-9,:);
 X=[2*Q.x-1,2*Q.y./Q.H_W-1,(Q.H_W-1)/.2];
 P=evalnet(X,S); B=evalnet(X,M); R=[Q.u,Q.v];
 fprintf('AR %g: PINN RMSE %.6f, MLP RMSE %.6f; MATLAB PINN time %.6g s, MLP %.6g s\n',ar,sqrt(mean(sum((P(:,1:2)-R).^2,2))),sqrt(mean(sum((B(:,1:2)-R).^2,2))),timeit(@()evalnet(X,S)),timeit(@()evalnet(X,M)));
 Q.PINN_u=P(:,1);Q.PINN_v=P(:,2);Q.MLP_u=B(:,1);Q.MLP_v=B(:,2);
 writetable(Q,sprintf('MATLAB_AR%g.csv',ar));
end
function p=evalnet(x,s)
p=tanh(x*s.W1+s.b1);p=tanh(p*s.W2+s.b2);p=tanh(p*s.W3+s.b3);p=p*s.W4+s.b4;
end
