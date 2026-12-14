function [outFF, info] = solve_cell_paper_data(experts, mode)
% SPC-OCA optimisation for three experts and three periods.
% Input: experts(e,t,degree), size 3x3x2, normalized valid FFNs.
% Requires Optimization Toolbox fmincon (algorithm sqp).
if nargin<2, mode='pair'; end
assert(isequal(size(experts),[3 3 2]),'Frozen solver expects 3x3x2');
assert(all(isfinite(experts(:))) && min(experts(:))>=0 && max(experts(:))<=1,'Invalid degrees');
assert(max(sum(experts.^3,3),[],'all')<1+1e-10,'Illegal FFN');
N=3; W=ones(3,1)/3;
M=eye(6)/3; G=eye(4)/2; H=chol(M); J=chol(G);
D=kron(diff(eye(3),1,1),eye(2));
A=[0,-1;-1,1/sqrt(3);1,1/sqrt(3)]; AZ=kron(eye(3),A);
B=repmat([0;0;1],3,1); E=kron(ones(3,1),eye(2));
C=(M\D')/((D*(M\D')));
P=zeros(3,6);
for e=1:3
  ff=reshape(experts(e,:,:),3,2);
  u=ff(:,1).^3;v=ff(:,2).^3;
  q=[u+v/2,sqrt(3)*v/2];
  P(e,:)=reshape(q.',1,6);
end
if strcmp(mode,'pair')
  pairs=[1 2;1 3;2 3]; ds=zeros(3,1);
  for k=1:3, ds(k)=norm((P(pairs(k,1),:)-P(pairs(k,2),:))*H);end
  [~,ind]=min(ds); lab=ones(3,1);lab(pairs(ind,:))=0;
elseif strcmp(mode,'one')
  lab=zeros(3,1);
elseif strcmp(mode,'three')
  lab=(0:2)';
else
  error('Unknown grouping mode');
end
ug=unique(lab);K=numel(ug);ws=zeros(K,1);anch=zeros(K,4);
changes=(D*P.').';
for k=1:K
  ids=lab==ug(k);ws(k)=sum(W(ids));
  anch(k,:)=geom_median(changes(ids,:),W(ids)/ws(k),J).';
end
z0=geom_median(P,W,H);F0=state(z0);
L0=max(group_losses(D*z0));
[vp,Lp,dualGap]=process_center();
[zp,Fp,processLiftFlag,processLift]=lift(vp);
exitflag=NaN; main=struct('firstorderopt',NaN,'iterations',NaN,'funcCount',NaN,'message','Degenerate endpoints');
finalLiftFlag=NaN; finalLift=main; mainViolation=NaN; attempts=0;
dF=Fp-F0;dL=L0-Lp;
if dF<=1e-10 || dL<=1e-10
  if dL<=1e-10,z=z0;else,z=zp;end
  t=0;flag='DEGENERATE';
else
  fopt=optimoptions('fmincon','Algorithm','sqp','Display','off',...
    'SpecifyObjectiveGradient',true,'SpecifyConstraintGradient',true,...
    'MaxIterations',1300,'OptimalityTolerance',5e-11,'ConstraintTolerance',5e-9,...
    'StepTolerance',1e-13);
  zz=(z0+zp)/2;
  tau=max((state(zz)-F0)/dF,(max(group_losses(D*zz))-Lp)/dL)+1e-6;
  initials={[zz;min(1,tau)], [z0;1], [zp;1]};
  Aineq=[AZ,zeros(9,1)];
  ok=false;
  for it=1:numel(initials)
    try
      attempts=it;
      [cand,~,exitflag,main]=fmincon(@linobj,initials{it},Aineq,B,[],[],...
        [-inf(6,1);0],[inf(6,1);1],@regret_cons,fopt);
      [cv,~]=regret_cons(cand);
      if all(cv<2e-6) && all(Aineq*cand-B<=2e-6) && exitflag>=-1
        mainViolation=max([0; cv; Aineq*cand-B; -cand(7); cand(7)-1]);
        z=cand(1:6);t=cand(7);ok=true;break
      end
    catch err
      if it==numel(initials),rethrow(err);end
    end
  end
  if ~ok,error('SPC-OCA MATLAB minimax epigraph optimization failed');end
  % Fixed increments, best legal offset.
  [z,F,finalLiftFlag,finalLift]=lift(D*z);
  relF=(F-F0)/dF;relL=(max(group_losses(D*z))-Lp)/dL;
  if max(abs([relF-t,relL-t]))>2e-4
    error('SPC-OCA normalized-regret balance mismatch');
  end
  flag='NORMAL';
end
F=state(z);L=max(group_losses(D*z));
q=reshape(z,2,3).';
u=q(:,1)-q(:,2)/sqrt(3);v=2*q(:,2)/sqrt(3);
if min([u;v]) < -5e-8 || max(u+v)>1+5e-8,error('FFN chart constraint violation');end
outFF=[max(u,0).^(1/3),max(v,0).^(1/3)];
if any(sum(outFF.^3,2)>1+1e-7),error('Illegal output FFN');end
info=struct('groups',K,'labels',char('0'+lab.'),'F',F,'L',L,...
  'F0',F0,'L0',L0,'Fp',Fp,'Lp',Lp,'t',t,'flag',flag,...
  'rF',0,'rL',0,'process_center_dual_gap',dualGap);
info.max_triangle_violation=max([0; AZ*z-B]);
info.max_ffn_violation=max([0;sum(outFF.^3,2)-1]);
info.max_final_epigraph_violation=NaN;
if strcmp(flag,'NORMAL'),info.max_final_epigraph_violation=max([0;regret_cons([z;t])]);end
info.main_attempts=attempts;info.main_epigraph_violation=mainViolation;
flags=[processLiftFlag exitflag finalLiftFlag]; stats={processLift main finalLift};
keys={'process_lift','main','final_lift'};
for j=1:numel(keys)
  key=keys{j};s=stats{j};
  info.([key '_exitflag'])=flags(j);
  info.([key '_firstorderopt'])=s.firstorderopt;
  info.([key '_iterations'])=s.iterations;
  info.([key '_func_count'])=s.funcCount;
  info.([key '_message'])=string(strtrim(regexprep(s.message,'\s+',' ')));
end
% Additional read-only endpoint exports; no changes to solver computation.
info.state_endpoint_ffn=endpoint_ffn(z0);
info.process_endpoint_ffn=endpoint_ffn(zp);
if dF>1e-10,info.rF=(F-F0)/dF;end
if dL>1e-10,info.rL=(L-Lp)/dL;end

  function [val,grad]=state(z1)
    diff=P-repmat(z1.',3,1);
    vnorm=sqrt(sum((diff*H).^2,2));
    val=sum(W.*vnorm);
    grad=zeros(6,1);
    for a=1:3
      delta=z1-P(a,:).';
      grad=grad+W(a)*(M*delta)/max(vnorm(a),1e-10);
    end
  end
  function vals=group_losses(dz)
    vals=zeros(K,1);
    for j=1:K
      dif=dz-anch(j,:).';vals(j)=ws(j)*(dif.'*G*dif);
    end
  end
  function [pt,lopt,gap]=process_center()
    if K==1,pt=anch(1,:).';lopt=0;gap=0;return;end
    if K==2
      % Exact analytic solution to min_v max(w1||v-a1||_G^2,w2||v-a2||_G^2)
      sw=sqrt(ws(:));pt=(sw.'*anch).' /sum(sw);
      lopt=max(group_losses(pt));gap=0;return;
    end
    opts=optimoptions('fmincon','Algorithm','sqp','Display','off',...
      'SpecifyObjectiveGradient',true,'MaxIterations',600,'OptimalityTolerance',1e-10);
    starts=[ones(K,1)/K,eye(K)];bestGap=inf;
    for j=1:size(starts,2)
      alpha=fmincon(@dual_neg,starts(:,j),[],[],ones(1,K),1,...
        zeros(K,1),ones(K,1),[],opts);
      [vdual,~]=dual_value(alpha);wa=alpha.*ws;
      pt0=(anch.'*wa)/sum(wa);
      l0=max(group_losses(pt0));gap0=l0-vdual;
      if gap0<bestGap,pt=pt0;lopt=l0;bestGap=gap0;end
    end
    gap=bestGap;
    if gap>5e-6,error('Uncertified 3-group process center');end
  end
  function [value,grad]=dual_value(alpha)
    wa=alpha(:).*ws;total=sum(wa);
    center=(anch.'*wa)/total;
    quad=sum((anch*G).*anch,2);
    value=sum(wa.*quad)-total*(center.'*G*center);
    grad=zeros(K,1);
    for jj=1:K
      dif=anch(jj,:).'-center;
      grad(jj)=ws(jj)*(dif.'*G*dif);
    end
  end
  function [value,grad]=dual_neg(alpha)
    [value,grad]=dual_value(alpha);value=-value;grad=-grad;
  end
  function [z1,f1,liftFlag,liftOutput]=lift(targetChanges)
    aa=AZ*E;bb=B-AZ*C*targetChanges;
    options=optimoptions('fmincon','Algorithm','sqp','Display','off',...
       'SpecifyObjectiveGradient',true,'MaxIterations',900,...
       'OptimalityTolerance',1e-10,'ConstraintTolerance',5e-9);
    u0=[.5;sqrt(3)/6];
    [u,~,liftFlag,liftOutput]=fmincon(@liftstate,u0,aa,bb,[],[],[],[],[],options);
    z1=E*u+C*targetChanges;
    if max(AZ*z1-B)>5e-7,error('Infeasible SPC-OCA process lift');end
    f1=state(z1);
    function [v,g]=liftstate(x)
      [v,g0]=state(E*x+C*targetChanges);g=E.'*g0;
    end
  end
  function [val,g]=linobj(x)
    val=x(7);g=[zeros(6,1);1];
  end
  function [c,ceq,GC,GCeq]=regret_cons(x)
    zz=x(1:6);tt=x(7);dz=D*zz;
    [fz,gf]=state(zz);
    gl=group_losses(dz);
    c=[(fz-F0)/dF-tt;(gl-Lp)/dL-tt];ceq=[];
    GC=zeros(7,K+1);
    GC(:,1)=[gf/dF;-1];
    for kk=1:K
      dif=dz-anch(kk,:).';
      gg=2*ws(kk)*(D.'*G*dif)/dL;
      GC(:,kk+1)=[gg;-1];
    end
    GCeq=[];
  end
end

function center=geom_median(points,weights,T)
% Small-dimensional Weiszfeld, preserving frozen reference degeneracy logic.
points=double(points);w=double(weights(:));w=w/sum(w);
if numel(w)==1,center=points(1,:).';return;end
Y=points*T.';v=sum(Y.*w,1).';
for it=1:3000
  dist=sqrt(sum((Y-v.').^2,2));hits=find(dist<1e-11);
  if ~isempty(hits)
    a=hits(1);other=true(length(w),1);other(a)=false;
    resid=sum(((Y(other,:)-Y(a,:)).*(w(other)./max(dist(other),1e-15))),1);
    if norm(resid)<=w(a)+1e-10,center=points(a,:).';return;end
  end
  coeff=w./max(dist,1e-11);vn=(Y.'*coeff)/sum(coeff);
  if norm(vn-v)<1e-12,v=vn;break;end
  v=vn;
end
center=T\v;
end

function ff=endpoint_ffn(z)
q=reshape(z,2,3).';
u=q(:,1)-q(:,2)/sqrt(3);v=2*q(:,2)/sqrt(3);
assert(min([u;v])>=-5e-8 && max(u+v)<=1+5e-8,'Endpoint outside legal geometry');
ff=[max(u,0).^(1/3),max(v,0).^(1/3)];
end
